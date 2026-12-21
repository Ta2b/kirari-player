// The CUDA backend's pieces tested alone: the shared activation zone with a simulated pool (without a card),
// the layout of the planes uploaded from the host, the artifact key of the image networks, and the timing
// pairs (with a card).
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "gpu/nvidia/backend.h"
#include "gpu/nvidia/io/host_upload.h"
#include "gpu/nvidia/nets/image_key.h"
#include "gpu/nvidia/sched/activations.h"
#include "gpu/nvidia/sched/gpu_timing.h"

namespace {

using namespace kirari;
using namespace kirari::gpu::cuda;

// A simulated pool: host blocks, a cap on the bytes held at the same time, each free recorded.
struct FakePool {
  std::size_t ceiling = 0;
  std::size_t held = 0;
  std::vector<std::unique_ptr<std::byte[]>> blocks;
  std::vector<std::size_t> sizes;
  std::vector<void*> released;

  void attach(SharedActivations& zone) {
    zone.set_pool(
        [this](std::size_t bytes) -> void* {
          if (held + bytes > ceiling) return nullptr;
          held += bytes;
          blocks.push_back(std::make_unique<std::byte[]>(bytes));
          sizes.push_back(bytes);
          return blocks.back().get();
        },
        [this](void* memory) {
          for (std::size_t i = 0; i < blocks.size(); ++i) {
            if (blocks[i].get() == memory) held -= sizes[i];
          }
          released.push_back(memory);
        });
  }
};

constexpr std::int64_t kMiB = std::int64_t{1} << 20;

}  // namespace

TEST_CASE("Shared activations: the area grows, the old one is given back and the generation changes (B01-09)",
          "[backend_cuda][no_gpu]") {
  FakePool pool{.ceiling = 8 << 20};
  {
    SharedActivations zone;
    pool.attach(zone);
    REQUIRE(zone.reserve(kMiB));
    void* first = zone.data();
    const std::uint64_t generation = zone.generation();
    REQUIRE(zone.reserve(kMiB / 2));  // smaller: nothing moves
    CHECK(zone.data() == first);
    CHECK(zone.generation() == generation);
    REQUIRE(zone.reserve(2 * kMiB));
    CHECK(zone.bytes() == 2 * kMiB);
    CHECK(zone.generation() != generation);
    REQUIRE(pool.released.size() == 1);
    CHECK(pool.released.front() == first);
  }
  CHECK(pool.released.size() == 2);  // the last zone returned at destruction
  CHECK(pool.held == 0);
}

TEST_CASE("Shared activations: a refusal to grow keeps the area of the engines already placed (B01-01)",
          "[backend_cuda][no_gpu]") {
  FakePool pool{.ceiling = 5 << 19};  // 2.5 MB: enough for 2 MB, not for 1 + 2 nor for 4
  SharedActivations zone;
  pool.attach(zone);
  REQUIRE(zone.reserve(kMiB));
  // 1 + 2 MB refused together: the old one goes, the new one passes alone.
  REQUIRE(zone.reserve(2 * kMiB));
  CHECK(zone.bytes() == 2 * kMiB);
  // 4 MB refused even alone: refusal, and the zone goes back to its previous size for the SPAN already
  // placed.
  const std::uint64_t generation = zone.generation();
  const auto refused = zone.reserve(4 * kMiB);
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::GpuMemoryExhausted);
  CHECK(zone.data() != nullptr);
  CHECK(zone.bytes() == 2 * kMiB);
  CHECK(zone.generation() != generation);  // new address: the engines are placed on it again
}

TEST_CASE("Shared activations: with no memory at all, refusal and empty area", "[backend_cuda][no_gpu]") {
  FakePool pool{.ceiling = 0};
  SharedActivations zone;
  pool.attach(zone);
  const auto refused = zone.reserve(kMiB);
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::GpuMemoryExhausted);
  CHECK(zone.data() == nullptr);
  CHECK(zone.bytes() == 0);
}

TEST_CASE("Shared activations: the kept encoding holds as long as no engine writes above it (C03-01)",
          "[backend_cuda][no_gpu]") {
  SharedActivations zone;
  int rife = 0, span = 0, drba = 0;  // addresses that name the engines
  zone.used(&span, 40 * kMiB);       // SPAN on the same zone: its activations
  CHECK(zone.activation_peak() == 40 * kMiB);
  // Fused RIFE places its buffers above the highest whole engine, and keeps them.
  const std::int64_t from = zone.activation_peak();
  zone.wrote(&rife, from + 8 * kMiB);
  zone.keep(&rife, from);
  CHECK(zone.kept_by(&rife));
  CHECK_FALSE(zone.kept_by(&drba));
  // SPAN runs again between two RIFE calls (a single lane): it only writes below the kept buffers.
  zone.used(&span, 40 * kMiB);
  CHECK(zone.kept_by(&rife));
  // RIFE itself rewrites its buffers: still its own.
  zone.wrote(&rife, from + 8 * kMiB);
  CHECK(zone.kept_by(&rife));
  // A larger whole engine writes over them: the encoding is lost, RIFE redoes it.
  zone.used(&span, 50 * kMiB);
  CHECK_FALSE(zone.kept_by(&rife));
  CHECK(zone.activation_peak() == 50 * kMiB);
  // Fused DistilDRBA writing above the limit does the same.
  zone.keep(&rife, 50 * kMiB);
  zone.wrote(&drba, 50 * kMiB + 1);
  CHECK_FALSE(zone.kept_by(&rife));
  CHECK_FALSE(zone.kept_by(nullptr));
}

TEST_CASE("Shared activations: two fused engines, two regions, two kept encodings",
          "[backend_cuda][no_gpu]") {
  SharedActivations zone;
  int full = 0, half = 0, span = 0;
  zone.used(&span, 40 * kMiB);
  // Full RIFE then half-size RIFE (per-pair scale): the second region above the first.
  const std::int64_t a = zone.region_offset(&full, 10 * kMiB, 100 * kMiB + 3);
  const std::int64_t b = zone.region_offset(&half, 5 * kMiB, 25 * kMiB);
  CHECK(a == 40 * kMiB);
  CHECK(b == 140 * kMiB + 256);  // the end of the first, aligned on 256 bytes
  CHECK(zone.region_offset(&full, 10 * kMiB, 100 * kMiB + 3) == a);  // stable from one call to the next
  zone.wrote(&full, a, a + 100 * kMiB + 3);
  zone.keep(&full, a, a + 100 * kMiB + 3);
  zone.wrote(&half, b, b + 25 * kMiB);
  zone.keep(&half, b, b + 25 * kMiB);
  CHECK(zone.kept_by(&full));  // the half-size one did not write over the full one's encoding
  CHECK(zone.kept_by(&half));
  zone.used(&span, 40 * kMiB);  // SPAN below both regions
  CHECK(zone.kept_by(&full));
  CHECK(zone.kept_by(&half));
  // Higher activations: both regions move up, and the write erases what it covers.
  zone.used(&span, 60 * kMiB);
  CHECK_FALSE(zone.kept_by(&full));
  CHECK(zone.kept_by(&half));
  CHECK(zone.region_offset(&full, 10 * kMiB, 100 * kMiB + 3) == 60 * kMiB);
  // With the full one gone, the half-size one moves down to its place.
  zone.drop_region(&full);
  CHECK(zone.region_offset(&half, 5 * kMiB, 25 * kMiB) == 60 * kMiB);
  CHECK_FALSE(zone.kept_by(&full));
}

TEST_CASE("Shared activations: an engine refused on an area leaves no region there (E05-03)",
          "[backend_cuda][no_gpu]") {
  FakePool pool{.ceiling = 4 << 20};
  SharedActivations zone;
  pool.attach(zone);
  int rife = 0, drba = 0, retry = 0;
  const std::int64_t a = zone.region_offset(&rife, 0, kMiB);
  REQUIRE(zone.reserve_region(&rife, false, a + kMiB));
  // DistilDRBA loads above RIFE, the area refuses to grow: the failed engine's region goes with it.
  const std::int64_t b = zone.region_offset(&drba, 0, 60 * kMiB);
  CHECK(b == kMiB);
  const auto refused = zone.reserve_region(&drba, false, b + 60 * kMiB);
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::GpuMemoryExhausted);
  // "Retry": the next engine takes the same place, not one 60 MiB higher.
  CHECK(zone.region_offset(&retry, 0, kMiB) == kMiB);
  // An engine that already held the area keeps its region through a refused growth: its destructor drops it.
  REQUIRE_FALSE(zone.reserve_region(&rife, true, 8 * kMiB));
  CHECK(zone.region_offset(&retry, 0, kMiB) == kMiB);
}

TEST_CASE("Compute lanes: two lanes from 7.5 GiB of memory and 4.4 GiB free (C01-09)",
          "[backend_cuda][no_gpu]") {
  constexpr std::size_t kGiB = std::size_t{1} << 30;
  constexpr int lanes = static_cast<int>(gpu::kLanes);
  REQUIRE(lanes > 1);
  CHECK(CudaBackend::lane_count(8 * kGiB, 7 * kGiB) == lanes);
  constexpr std::size_t kMebi = std::size_t{1} << 20;
  CHECK(CudaBackend::lane_count(15 * kGiB / 2, 4506 * kMebi) == lanes);  // both bounds included
  // Log of a real playback: 4557 MiB free on a 12 GB card, a browser holding 4.4 GB.
  CHECK(CudaBackend::lane_count(12 * kGiB, 4557 * kMebi) == lanes);
  CHECK(CudaBackend::lane_count(15 * kGiB / 2 - 1, 7 * kGiB) == 1);  // a 6 GB card, or an 8 GB card that lies
  CHECK(CudaBackend::lane_count(6 * kGiB, 6 * kGiB) == 1);
  CHECK(CudaBackend::lane_count(16 * kGiB, 4506 * kMebi - 1) == 1);  // a game already holds the card
  CHECK(CudaBackend::lane_count(0, 0) == 1);
}

TEST_CASE("Host uploads: plane layout, odd sizes included (B01-09)", "[backend_cuda][no_gpu]") {
  constexpr int w = 1919;
  constexpr int h = 1079;
  constexpr std::size_t cw = 960;
  constexpr std::size_t ch = 540;
  using Layout = HostUploads::Layout;
  const auto check = [](PixelFormat format, Layout want) {
    CAPTURE(static_cast<int>(format));
    const auto got = HostUploads::layout(format, w, h);
    REQUIRE(got);
    CHECK(got->planes == want.planes);
    CHECK(got->row_bytes == want.row_bytes);
    CHECK(got->rows == want.rows);
  };
  check(PixelFormat::Nv12, {.planes = 2, .row_bytes = {w, 2 * cw, 0}, .rows = {h, ch, 0}});
  check(PixelFormat::P010, {.planes = 2, .row_bytes = {2 * w, 4 * cw, 0}, .rows = {h, ch, 0}});
  check(PixelFormat::P016, {.planes = 2, .row_bytes = {2 * w, 4 * cw, 0}, .rows = {h, ch, 0}});
  check(PixelFormat::Yuv420p, {.planes = 3, .row_bytes = {w, cw, cw}, .rows = {h, ch, ch}});
  check(PixelFormat::Yuv420p10, {.planes = 3, .row_bytes = {2 * w, 2 * cw, 2 * cw}, .rows = {h, ch, ch}});
  // 4:2:2: half in width only; 4:4:4: the whole chroma.
  check(PixelFormat::Yuv422p16, {.planes = 3, .row_bytes = {2 * w, 2 * cw, 2 * cw}, .rows = {h, h, h}});
  check(PixelFormat::Yuv444p16, {.planes = 3, .row_bytes = {2 * w, 2 * w, 2 * w}, .rows = {h, h, h}});
  CHECK_FALSE(HostUploads::layout(PixelFormat::Rgba16Unorm, w, h));
  CHECK_FALSE(HostUploads::layout(PixelFormat::Nv12, 0, h));
  CHECK_FALSE(HostUploads::layout(PixelFormat::Nv12, w, -1));
}

// An NV12 image in host memory, of a repeated byte.
class HostNv12 final : public FrameData {
 public:
  HostNv12(int w, int h, std::byte value)
      : w_(static_cast<std::size_t>(w)),
        luma_(w_ * static_cast<std::size_t>(h), value),
        chroma_(w_ * static_cast<std::size_t>(h / 2), value) {}
  FrameMemory memory() const override { return FrameMemory::Host; }
  int plane_count() const override { return 2; }
  std::span<const std::byte> host_plane(int plane) const override { return plane == 0 ? luma_ : chroma_; }
  std::size_t host_stride(int /*plane*/) const override { return w_; }
  std::uintptr_t native_plane(int /*plane*/) const override { return 0; }
  std::size_t native_pitch(int /*plane*/) const override { return 0; }
  std::uintptr_t ready_event() const override { return 0; }
  std::uint64_t ready_value() const override { return 0; }

 private:
  std::size_t w_;
  std::vector<std::byte> luma_;
  std::vector<std::byte> chroma_;
};

TEST_CASE("Host uploads: the same source ingested twice is uploaded only once (C32-03)",
          "[backend_cuda][cuda]") {
  if (!test::has_cuda()) SKIP("no NVIDIA GPU");
  constexpr int w = 64;
  constexpr int h = 32;
  cudaStream_t one = nullptr;
  cudaStream_t other = nullptr;
  REQUIRE(cudaStreamCreateWithFlags(&one, cudaStreamNonBlocking) == cudaSuccess);
  REQUIRE(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking) == cudaSuccess);
  {
    const auto layout = HostUploads::layout(PixelFormat::Nv12, w, h);
    REQUIRE(layout);
    const auto frame = [&](std::uint32_t id, std::uint32_t epoch, std::shared_ptr<const FrameData> data) {
      DecodedFrame f;
      f.id = SourceId{id};
      f.epoch = epoch;
      f.width = w;
      f.height = h;
      f.data = std::move(data);
      return f;
    };
    const DecodedFrame a = frame(1, 0, std::make_shared<HostNv12>(w, h, std::byte{7}));
    const DecodedFrame b = frame(2, 0, std::make_shared<HostNv12>(w, h, std::byte{9}));
    GpuTiming timing("send", {});
    HostUploads uploads;
    const auto read_luma = [](const HostUploads::Planes& planes) {
      std::byte got{};
      REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
      REQUIRE(cudaMemcpy(&got, planes.luma, 1, cudaMemcpyDeviceToHost) == cudaSuccess);
      return got;
    };
    auto sent = uploads.upload(a, *layout, one, timing);
    REQUIRE(sent);
    REQUIRE(uploads.consumed(one));
    // The same source on another queue: the same planes, without a new upload.
    auto again = uploads.upload(a, *layout, other, timing);
    REQUIRE(again);
    REQUIRE(uploads.consumed(other));
    CHECK(again->luma == sent->luma);
    CHECK(again->chroma == sent->chroma);
    CHECK(read_luma(*again) == std::byte{7});
    // Another source, then the first back with another epoch (after a seek): uploaded.
    auto next = uploads.upload(b, *layout, one, timing);
    REQUIRE(next);
    REQUIRE(uploads.consumed(one));
    CHECK(next->luma != sent->luma);
    CHECK(read_luma(*next) == std::byte{9});
    auto later = uploads.upload(frame(1, 1, a.data), *layout, one, timing);
    REQUIRE(later);
    REQUIRE(uploads.consumed(one));
    CHECK(later->luma != next->luma);
  }
  REQUIRE(cudaStreamDestroy(one) == cudaSuccess);
  REQUIRE(cudaStreamDestroy(other) == cudaSuccess);
}

TEST_CASE("Artifact key of the image networks: read back as written, refused for another engine or malformed",
          "[backend_cuda][no_gpu]") {
  const ImageKey key{.crc = 0x0a1b2c3dU, .height = 540, .width = 960};
  const std::string text = format_image_key(kSpanKeyPrefix, key);
  CHECK(text == "span-fp8:0a1b2c3d:540x960");
  const auto read = parse_image_key(kSpanKeyPrefix, text);
  REQUIRE(read);
  CHECK(read->crc == key.crc);
  CHECK(read->height == 540);
  CHECK(read->width == 960);
  CHECK_FALSE(parse_image_key(kArtcnnKeyPrefix, text));
  CHECK(parse_image_key(kArtcnnKeyPrefix, format_image_key(kArtcnnKeyPrefix, key)));
  for (const char* bad : {"span-fp8:a1b2c3d:540x960", "span-fp8:0a1b2c3d540x960", "span-fp8:0a1b2c3g:540x960",
                          "span-fp8:0a1b2c3d:540x", "span-fp8:0a1b2c3d:540x960 ", "span-fp8:0a1b2c3d:0x960",
                          "span-fp8:0a1b2c3d:-540x960", "span-fp8:0a1b2c3d:540"})
    CHECK_FALSE(parse_image_key(kSpanKeyPrefix, bad));
}

TEST_CASE("GPU timing: a pair left open or finished on another queue does not count (B01-06)",
          "[backend_cuda][cuda]") {
  if (!test::has_cuda()) SKIP("no NVIDIA GPU");
  cudaStream_t one = nullptr;
  cudaStream_t other = nullptr;
  REQUIRE(cudaStreamCreateWithFlags(&one, cudaStreamNonBlocking) == cudaSuccess);
  REQUIRE(cudaStreamCreateWithFlags(&other, cudaStreamNonBlocking) == cudaSuccess);
  {
    GpuTiming timing("trial", {});
    timing.begin(one);  // step exited with an error: never closed
    timing.begin(one);
    timing.end(one);
    timing.begin(one);
    timing.end(other);  // end on another lane: abandoned
    timing.end(one);    // already abandoned: nothing
    timing.begin(one);
    timing.end(one);
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    CHECK(timing.profile().count == 2);
  }
  CHECK(cudaStreamDestroy(one) == cudaSuccess);
  CHECK(cudaStreamDestroy(other) == cudaSuccess);
}
