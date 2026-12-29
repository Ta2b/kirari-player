// Extensions of the vertical slice (gpu/kernel_ops.h) on the Vulkan backend, against the same references as
// the CUDA backend: reduction fused into ingestion, RIFE input from RGB, pair measurements, largest
// displacement, warp with kept poses.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_rig.h"
#include "gpu/vulkan/backend/io/kernel_ops.h"
#include "gpu/vulkan/backend/io/reduce_weights.h"
#include "kernels/ref/frame_stats.h"
#include "kernels/ref/resample.h"
#include "kernels/ref/rife.h"
#include "kernels/ref/warp.h"
#include "kernels/spec/rife.h"
#include "kernels/spec/tolerance.h"
#include "worse.h"

using namespace kirari;
using namespace kirari::gpu;
using namespace kirari::gpu::vk::test;
using kirari::test::worse;
namespace k = kirari::kernels;

namespace {

k::RgbImage download(vk::VulkanBackend& backend, const TensorBuffer& t, int w, int h) {
  const std::size_t element = t.tensor().type == TensorType::F16 ? 2 : 4;
  return rgb_from(read_tensor(backend, t.tensor(), element * 3 * static_cast<std::size_t>(w * h)), w, h,
                  t.tensor().type);
}

// Kernel of the filtered reduction (slice_kernels.cu): triangle, Spline36 or cubic B, C.
double reduce_weight(const Reduction& r, double d) {
  d = std::fabs(d);
  if (r.kind == ReduceKind::Triangle) return std::max(0.0, 1.0 - d);
  if (r.kind == ReduceKind::Spline36) {
    if (d < 1.0) return ((13.0 / 11.0 * d - 453.0 / 209.0) * d - 3.0 / 209.0) * d + 1.0;
    if (d < 2.0) return ((-6.0 / 11.0 * (d - 1) + 270.0 / 209.0) * (d - 1) - 156.0 / 209.0) * (d - 1);
    if (d < 3.0) return ((1.0 / 11.0 * (d - 2) - 45.0 / 209.0) * (d - 2) + 26.0 / 209.0) * (d - 2);
    return 0.0;
  }
  const double b = r.b;
  const double c = r.c;
  if (d < 1.0) return ((12 - 9 * b - 6 * c) * d * d * d + (-18 + 12 * b + 6 * c) * d * d + (6 - 2 * b)) / 6.0;
  if (d < 2.0)
    return ((-b - 6 * c) * d * d * d + (6 * b + 30 * c) * d * d + (-12 * b - 48 * c) * d + (8 * b + 24 * c)) /
           6.0;
  return 0.0;
}

// The filtered reduction as the CUDA backend defines it, in double, clamped borders.
k::RgbImage reduce(const k::RgbImage& in, int ow, int oh, const Reduction& r) {
  const int w = in.width();
  const int h = in.height();
  const double sx = static_cast<double>(w) / ow;
  const double sy = static_cast<double>(h) / oh;
  const double radius = r.kind == ReduceKind::Triangle ? 1.0 : r.kind == ReduceKind::Spline36 ? 3.0 : 2.0;
  k::RgbImage out(ow, oh);
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < oh; ++y) {
      for (int x = 0; x < ow; ++x) {
        const double cx = (x + 0.5) * sx - 0.5;
        const double cy = (y + 0.5) * sy - 0.5;
        double sum = 0.0;
        double total = 0.0;
        for (int j = static_cast<int>(std::ceil(cy - radius * sy));
             j <= static_cast<int>(std::floor(cy + radius * sy)); ++j) {
          const double wy = reduce_weight(r, (j - cy) / sy);
          for (int i = static_cast<int>(std::ceil(cx - radius * sx));
               i <= static_cast<int>(std::floor(cx + radius * sx)); ++i) {
            const double wx = reduce_weight(r, (i - cx) / sx);
            sum +=
                wx * wy *
                in.planes[static_cast<std::size_t>(c)].at(std::clamp(i, 0, w - 1), std::clamp(j, 0, h - 1));
            total += wx * wy;
          }
        }
        out.planes[static_cast<std::size_t>(c)].at(x, y) = static_cast<float>(sum / total);
      }
    }
  }
  return out;
}

std::vector<TensorType> types_of(const vk::VulkanBackend& backend) {
  std::vector<TensorType> types{TensorType::F32};
  if (backend.profile().target.f16_storage) types.push_back(TensorType::F16);
  return types;
}

// The reference motion and its tensors: planes 32 × 20, window 24 × 16 at (4, 2).
struct MotionPair {
  k::ref::Motion ref;
  std::unique_ptr<TensorBuffer> flow;
  std::unique_ptr<TensorBuffer> mask;
  Motion gpu() const { return {.flow = flow->tensor(), .mask = mask->tensor(), .area = ref.area}; }
};

MotionPair motion_of(vk::VulkanBackend& backend, TensorType type, std::uint32_t seed, float scale) {
  MotionPair m;
  m.ref.area = {4, 2, 24, 16};
  for (std::size_t c = 0; c < 4; ++c) {
    m.ref.flow[c] =
        stored(synthetic_rgb(32, 20, seed + static_cast<std::uint32_t>(c), -scale, scale), type).planes[0];
  }
  m.ref.mask = stored(synthetic_rgb(32, 20, seed + 4), type).planes[0];
  m.flow = rgb_tensor(backend, 32, 20, type, 4);
  m.mask = rgb_tensor(backend, 32, 20, type, 1);
  write_tensor(backend, m.flow->tensor(), planes_bytes(m.ref.flow, type));
  write_tensor(backend, m.mask->tensor(), planes_bytes(std::span(&m.ref.mask, 1), type));
  return m;
}

}  // namespace

TEST_CASE("Fused reduction: normalized tables, window inside the source",
          "[vk_backend][kernels][no_device]") {
  for (const Reduction r : {Reduction{.kind = ReduceKind::Triangle}, Reduction{.kind = ReduceKind::Spline36},
                            Reduction{.kind = ReduceKind::Cubic, .b = 0.0F, .c = 0.5F}}) {
    for (const auto [src, dst] :
         {std::array{1920, 1280}, std::array{96, 64}, std::array{10, 10}, std::array{7, 2}}) {
      CAPTURE(static_cast<int>(r.kind), src, dst);
      const auto table = vk::reduction_weights(src, dst, r);
      REQUIRE(table);
      for (int x = 0; x < dst; ++x) {
        const int start = table->start[static_cast<std::size_t>(x)];
        CHECK(start >= 0);
        CHECK(start + static_cast<int>(table->taps) <= src);
        double sum = 0.0;
        for (std::uint32_t j = 0; j < table->taps; ++j)
          sum += table->w[static_cast<std::size_t>(x) * table->taps + j];
        CHECK(std::fabs(sum - 1.0) < 1e-5);
      }
    }
  }
  // At scale 1, the triangle only keeps the pixel itself.
  const auto same = vk::reduction_weights(8, 8, {.kind = ReduceKind::Triangle});
  REQUIRE(same);
  for (int x = 0; x < 8; ++x) {
    for (std::uint32_t j = 0; j < same->taps; ++j) {
      const bool self = same->start[static_cast<std::size_t>(x)] + static_cast<int>(j) == x;
      CHECK(same->w[static_cast<std::size_t>(x) * same->taps + j] == (self ? 1.0F : 0.0F));
    }
  }
  CHECK_FALSE(vk::reduction_weights(64, 96, {.kind = ReduceKind::Triangle}));
  CHECK_FALSE(vk::reduction_weights(96, 64, {.kind = ReduceKind::Cubic, .b = NAN}));
}

TEST_CASE("KernelOps: reductions fused into ingestion, against the definition", "[vk_backend][kernels]") {
  TempDir dir("reduction");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  constexpr int w = 96;
  constexpr int h = 54;
  constexpr int ow = 64;
  constexpr int oh = 36;
  const k::YuvImage image = synthetic_yuv(k::Format::Nv12, w, h, 7);
  const DecodedFrame frame = host_frame(
      image,
      ColorInfo{.matrix = ColorMatrix::Bt709, .range = ColorRange::Limited, .siting = ChromaSiting::Left}, 7);
  auto full = rgb_tensor(*backend, w, h, TensorType::F32);
  auto small = rgb_tensor(*backend, ow, oh, TensorType::F32);
  REQUIRE(ops.ingest(frame, {}, full->tensor()));
  const k::RgbImage base = download(*backend, *full, w, h);

  REQUIRE(ops.ingest(frame, {.reduce = {.kind = ReduceKind::Area}}, small->tensor()));
  const auto area = k::ref::resize(base, ow, oh, k::Filter::Area);
  REQUIRE(area);
  CHECK(max_abs_diff(download(*backend, *small, ow, oh), *area) < 1e-5F);

  for (const Reduction r : {Reduction{.kind = ReduceKind::Triangle}, Reduction{.kind = ReduceKind::Spline36},
                            Reduction{.kind = ReduceKind::Cubic, .b = 0.0F, .c = 0.5F},
                            Reduction{.kind = ReduceKind::Cubic, .b = 1.0F / 3.0F, .c = 1.0F / 3.0F}}) {
    CAPTURE(static_cast<int>(r.kind), r.b, r.c);
    REQUIRE(ops.ingest(frame, {.reduce = r}, small->tensor()));
    CHECK(max_abs_diff(download(*backend, *small, ow, oh), reduce(base, ow, oh, r)) < 1e-5F);
  }
  auto big = rgb_tensor(*backend, 2 * w, h, TensorType::F32);
  const auto refused = ops.ingest(frame, {}, big->tensor());
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::ShapeInvalid);
}

TEST_CASE("KernelOps: RIFE input from two RGB frames, then the next pair, against kernels/ref",
          "[vk_backend][kernels]") {
  TempDir dir("rife_input");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  for (const TensorType type : types_of(*backend)) {
    CAPTURE(static_cast<int>(type));
    const k::RgbImage a = stored(synthetic_rgb(70, 38, 21), type);
    const k::RgbImage b = stored(synthetic_rgb(70, 38, 22), type);
    auto ta = rgb_tensor(*backend, 70, 38, type);
    auto tb = rgb_tensor(*backend, 70, 38, type);
    write_tensor(*backend, ta->tensor(), rgb_bytes(a, type));
    write_tensor(*backend, tb->tensor(), rgb_bytes(b, type));
    const k::RifeGeometry g = k::rife_geometry(70, 38);
    // ref::rife_input takes the images already padded: the chain's studio black (0) around them.
    const auto pad = [&](const k::RgbImage& i) {
      k::RgbImage p(g.padded_width, g.padded_height, 0.0F);
      for (std::size_t c = 0; c < 3; ++c) {
        for (int y = 0; y < 38; ++y) {
          for (int x = 0; x < 70; ++x) p.planes[c].at(x + g.left, y + g.top) = i.planes[c].at(x, y);
        }
      }
      return p;
    };
    // v1: the 11 planes; v2: the first 7, the grid is in the graph.
    for (const int planes : {k::kRifeInputChannels, k::kRifeV2InputChannels}) {
      CAPTURE(planes);
      auto input = rgb_tensor(*backend, g.padded_width, g.padded_height, type, planes);
      const auto check = [&](const k::RgbImage& first, const k::RgbImage& second, float t) {
        const auto want = k::ref::rife_input(pad(first), pad(second), t);
        REQUIRE(want);
        const std::size_t element = type == TensorType::F16 ? 2 : 4;
        const std::size_t plane =
            static_cast<std::size_t>(g.padded_width) * static_cast<std::size_t>(g.padded_height);
        const auto got = planes_from(
            read_tensor(*backend, input->tensor(), element * plane * static_cast<std::size_t>(planes)),
            g.padded_width, g.padded_height, planes, type);
        for (int c = 0; c < planes; ++c) {
          CAPTURE(c);
          k::RgbImage expect(g.padded_width, g.padded_height);
          expect.planes[0] = (*want)[static_cast<std::size_t>(c)];
          float worst = 0.0F;
          const k::PlaneF stored_plane = stored(expect, type).planes[0];
          for (std::size_t i = 0; i < plane; ++i)
            worst = worse(worst, std::fabs(got[static_cast<std::size_t>(c)].data[i] - stored_plane.data[i]));
          CHECK(worst <= k::tolerance::kRgbF16);
        }
      };
      for (const float t : {0.5F, 0.25F}) {
        CAPTURE(t);
        REQUIRE(ops.rife_input(ta->tensor(), tb->tensor(), t, input->tensor()));
        check(a, b, t);
      }
      // Next pair: the images and the instant alone, rife_input's mesh stays.
      REQUIRE(ops.rife_pair(tb->tensor(), ta->tensor(), 0.75F, input->tensor()));
      check(b, a, 0.75F);
    }
    auto input = rgb_tensor(*backend, g.padded_width, g.padded_height, type, k::kRifeInputChannels);
    auto eight = rgb_tensor(*backend, g.padded_width, g.padded_height, type, 8);
    for (const bool pair : {false, true}) {
      CAPTURE(pair);
      const auto fill = [&](float t, const Tensor& into) {
        return pair ? ops.rife_pair(ta->tensor(), tb->tensor(), t, into)
                    : ops.rife_input(ta->tensor(), tb->tensor(), t, into);
      };
      const auto odd = fill(0.5F, eight->tensor());
      REQUIRE_FALSE(odd);
      CHECK(odd.error().code == RefusalCode::ShapeInvalid);
      const auto refused = fill(1.0F, input->tensor());
      REQUIRE_FALSE(refused);
      CHECK(refused.error().code == RefusalCode::FieldOutOfRange);
    }
  }
}

TEST_CASE("KernelOps: RIFE input whose frames stay where they are, then written for an engine that reads it",
          "[vk_backend][kernels]") {
  TempDir dir("rife_frames");
  auto backend = make_backend(dir.path());
  if (types_of(*backend).size() < 2) SKIP("device without 16-bit storage");
  auto& ops = dynamic_cast<vk::VulkanKernelOps&>(*backend->kernels());
  const auto frame = [&](int width, unsigned seed) {
    auto made = rgb_tensor(*backend, width, 38, TensorType::F16);
    write_tensor(*backend, made->tensor(),
                 rgb_bytes(stored(synthetic_rgb(width, 38, seed), TensorType::F16), TensorType::F16));
    return made;
  };
  const auto a = frame(48, 21), b = frame(48, 22), narrow = frame(46, 23);
  const auto want = rgb_tensor(*backend, 64, 64, TensorType::F16, k::kRifeInputChannels);
  const auto got = rgb_tensor(*backend, 64, 64, TensorType::F16, k::kRifeInputChannels);
  const auto bytes = [&](const Tensor& input) {
    return read_tensor(*backend, input, std::size_t{2} * 64 * 64 * k::kRifeInputChannels);
  };
  REQUIRE(ops.rife_frames(a->tensor(), b->tensor(), 0.25F, got->tensor()));
  REQUIRE(ops.placed(got->tensor()) != nullptr);
  REQUIRE(ops.rife_time(got->tensor(), 0.75F));
  REQUIRE(ops.write_whole(got->tensor()));
  CHECK(ops.placed(got->tensor()) == nullptr);
  REQUIRE(ops.rife_input(a->tensor(), b->tensor(), 0.75F, want->tensor()));
  CHECK(bytes(got->tensor()) == bytes(want->tensor()));
  // Once written, its instant is too, whole.
  REQUIRE(ops.rife_time(got->tensor(), 0.5F));
  REQUIRE(ops.rife_time(want->tensor(), 0.5F));
  CHECK(bytes(got->tensor()) == bytes(want->tensor()));
  // Columns that no engine reads by eight.
  const auto refused = ops.rife_frames(narrow->tensor(), narrow->tensor(), 0.5F, got->tensor());
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::FormatUnsupported);
}

// A factor of 11011/3200 at 165 Hz gives a new instant at each frame: the instant is a parameter word of the
// recording, not a word of its key, and kParameterSlots recordings are enough.
TEST_CASE("KernelOps: a thousand instants, a handful of recordings", "[vk_backend][kernels]") {
  TempDir dir("rife_times");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  auto& vulkan = dynamic_cast<vk::VulkanKernelOps&>(ops);
  const k::RifeGeometry g = k::rife_geometry(70, 38);
  auto ta = rgb_tensor(*backend, 70, 38, TensorType::F32);
  auto tb = rgb_tensor(*backend, 70, 38, TensorType::F32);
  write_tensor(*backend, ta->tensor(), rgb_bytes(synthetic_rgb(70, 38, 21), TensorType::F32));
  write_tensor(*backend, tb->tensor(), rgb_bytes(synthetic_rgb(70, 38, 22), TensorType::F32));
  auto input = rgb_tensor(*backend, g.padded_width, g.padded_height, TensorType::F32, k::kRifeInputChannels);
  REQUIRE(ops.rife_input(ta->tensor(), tb->tensor(), 0.5F, input->tensor()));
  const std::size_t plane =
      static_cast<std::size_t>(g.padded_width) * static_cast<std::size_t>(g.padded_height);
  const auto time_plane = [&] {
    const auto planes = planes_from(read_tensor(*backend, input->tensor(), 4 * plane * k::kRifeInputChannels),
                                    g.padded_width, g.padded_height, k::kRifeInputChannels, TensorType::F32);
    return planes[k::kRifeChannelTime];
  };
  const std::size_t before = vulkan.recordings();
  const auto all_equal = [&](const k::PlaneF& p, float t) {
    return std::ranges::all_of(p.data, [t](float v) { return v == t; });
  };
  // Each instant read back: the reused recording does have the requested instant.
  for (int n = 1; n < 40; ++n) {
    const float t = static_cast<float>(n) / 40.0F;
    CAPTURE(t);
    REQUIRE(ops.rife_time(input->tensor(), t));
    CHECK(all_equal(time_plane(), t));
  }
  // A thousand instants in a row without reading back: more runs queued than recordings.
  float last = 0.0F;
  for (int n = 1; n <= 1000; ++n) {
    last = static_cast<float>(n % 997 + 1) / 1001.0F;
    REQUIRE(ops.rife_time(input->tensor(), last));
  }
  CHECK(all_equal(time_plane(), last));
  CHECK(vulkan.recordings() - before <= vk::VulkanKernelOps::kParameterSlots);
  // rife_input's mesh has not moved.
  const auto planes = planes_from(read_tensor(*backend, input->tensor(), 4 * plane * k::kRifeInputChannels),
                                  g.padded_width, g.padded_height, k::kRifeInputChannels, TensorType::F32);
  const auto want = k::ref::rife_input(k::RgbImage(g.padded_width, g.padded_height, 0.0F),
                                       k::RgbImage(g.padded_width, g.padded_height, 0.0F), last);
  REQUIRE(want);
  for (const int c :
       {k::kRifeChannelMeshX, k::kRifeChannelMeshY, k::kRifeChannelStepX, k::kRifeChannelStepY}) {
    CAPTURE(c);
    const std::size_t ci = static_cast<std::size_t>(c);
    float worst = 0.0F;
    for (std::size_t i = 0; i < plane; ++i)
      worst = worse(worst, std::fabs(planes[ci].data[i] - (*want)[ci].data[i]));
    CHECK(worst <= 1e-6F);
  }
  // Outside ]0, 1[: refused before reusing a recording.
  const auto refused = ops.rife_time(input->tensor(), 1.0F);
  REQUIRE_FALSE(refused);
  CHECK(refused.error().code == RefusalCode::FieldOutOfRange);
}

TEST_CASE("KernelOps: measurements of an RGB pair returned right away", "[vk_backend][kernels]") {
  TempDir dir("scores_now");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  constexpr int w = 70;
  constexpr int h = 38;
  const k::RgbImage a = synthetic_rgb(w, h, 31);
  k::RgbImage b = a;
  for (int y = 32; y < h; ++y) {
    for (int x = 0; x < 32; ++x) b.planes[1].at(x, y) = std::min(1.0F, b.planes[1].at(x, y) + 0.25F);
  }
  auto ta = rgb_tensor(*backend, w, h, TensorType::F32);
  auto tb = rgb_tensor(*backend, w, h, TensorType::F32);
  write_tensor(*backend, ta->tensor(), rgb_bytes(a, TensorType::F32));
  write_tensor(*backend, tb->tensor(), rgb_bytes(b, TensorType::F32));

  const auto same = ops.scores_now(ta->tensor(), ta->tensor());
  REQUIRE(same);
  CHECK(same->identical);
  CHECK(same->scene_score == 0.0);
  CHECK(same->worst_block == 0);

  const auto got = ops.scores_now(ta->tensor(), tb->tensor());
  REQUIRE(got);
  // The definition of nets/rife/v1_kernels.cu, in double: BT.709 luma of RGB, truncated 16 × 16 blocks.
  constexpr int kBlock = 16;
  double total = 0.0;
  std::uint32_t worst = 0;
  for (int by = 0; by < h; by += kBlock) {
    for (int bx = 0; bx < w; bx += kBlock) {
      double block = 0.0;
      const int x1 = std::min(bx + kBlock, w);
      const int y1 = std::min(by + kBlock, h);
      for (int y = by; y < y1; ++y) {
        for (int x = bx; x < x1; ++x) {
          const auto luma = [&](const k::RgbImage& i) {
            return 0.2126 * i.planes[0].at(x, y) + 0.7152 * i.planes[1].at(x, y) +
                   0.0722 * i.planes[2].at(x, y);
          };
          block += std::fabs(luma(a) - luma(b));
        }
      }
      total += block;
      worst = std::max(worst, static_cast<std::uint32_t>(block / ((x1 - bx) * (y1 - by)) * 219.0 * 256.0));
    }
  }
  const double scene = total * (219.0 / 255.0) / (w * h);
  CHECK_FALSE(got->identical);
  CHECK(std::fabs(got->scene_score - scene) <= 1e-5 * scene);
  CHECK(std::abs(static_cast<int>(got->worst_block) - static_cast<int>(worst)) <= 1);
  CHECK(got->worst_block > 0);

  // In two steps: two measurements in flight, read back in any order, each once.
  const auto first = ops.scores_start(ta->tensor(), tb->tensor());
  const auto second = ops.scores_start(ta->tensor(), ta->tensor());
  REQUIRE(first);
  REQUIRE(second);
  const auto later = ops.scores_take(*second);
  REQUIRE(later);
  CHECK(later->identical);
  const auto earlier = ops.scores_take(*first);
  REQUIRE(earlier);
  CHECK(earlier->scene_score == got->scene_score);
  CHECK(earlier->worst_block == got->worst_block);
  CHECK_FALSE(ops.scores_take(*first));
  // A ticket overtaken by kPendingReadbacks launches is stale.
  const auto old = ops.scores_start(ta->tensor(), tb->tensor());
  REQUIRE(old);
  for (std::size_t k = 0; k < kPendingReadbacks; ++k) REQUIRE(ops.scores_start(ta->tensor(), tb->tensor()));
  CHECK_FALSE(ops.scores_take(*old));
  for (std::size_t k = 0; k < kPendingReadbacks; ++k) CHECK(ops.scores_take(*old + 1 + k));

  // scores_now while kPendingReadbacks tickets are in flight (DistilDRBA after a skipped frame: the bridge
  // and the next one, then SPAN's tile check): it makes none of them stale.
  std::array<std::uint64_t, kPendingReadbacks> flying{};
  for (std::uint64_t& ticket : flying) {
    auto started = ops.scores_start(ta->tensor(), tb->tensor());
    REQUIRE(started);
    ticket = *started;
  }
  const auto meanwhile = ops.scores_now(ta->tensor(), ta->tensor());
  REQUIRE(meanwhile);
  CHECK(meanwhile->identical);
  for (const std::uint64_t ticket : flying) {
    const auto taken = ops.scores_take(ticket);
    REQUIRE(taken);
    CHECK(taken->scene_score == got->scene_score);
  }
}

TEST_CASE("KernelOps: largest motion returned right away, against kernels/ref", "[vk_backend][kernels]") {
  TempDir dir("flow_max");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  for (const TensorType type : types_of(*backend)) {
    CAPTURE(static_cast<int>(type));
    const MotionPair m = motion_of(*backend, type, 41, 7.0F);
    const auto got = ops.flow_max_now(m.gpu());
    REQUIRE(got);
    const auto want = k::ref::flow_max(m.ref);
    REQUIRE(want);
    CHECK(*got == *want);
  }
}

TEST_CASE("KernelOps: warp with kept poses, against kernels/ref", "[vk_backend][kernels]") {
  TempDir dir("poses");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  for (const TensorType type : types_of(*backend)) {
    CAPTURE(static_cast<int>(type));
    const k::RgbImage a = stored(synthetic_rgb(24, 16, 51), type);
    const k::RgbImage b = stored(synthetic_rgb(24, 16, 52), type);
    auto ta = rgb_tensor(*backend, 24, 16, type);
    auto tb = rgb_tensor(*backend, 24, 16, type);
    auto out = rgb_tensor(*backend, 24, 16, type);
    write_tensor(*backend, ta->tensor(), rgb_bytes(a, type));
    write_tensor(*backend, tb->tensor(), rgb_bytes(b, type));
    const MotionPair now = motion_of(*backend, type, 53, 3.0F);
    const MotionPair before = motion_of(*backend, type, 58, 1.0F);
    const Motion previous = before.gpu();
    for (const bool held : {false, true}) {
      for (const float t : {0.25F, 0.5F, 0.75F}) {
        CAPTURE(held, t);
        REQUIRE(ops.warp_blend_poses(ta->tensor(), tb->tensor(), now.gpu(), held ? nullptr : &previous, t,
                                     out->tensor()));
        const auto want = k::ref::warp_blend_poses(a, b, now.ref, held ? nullptr : &before.ref, t);
        REQUIRE(want);
        CHECK(max_abs_diff(download(*backend, *out, 24, 16), stored(*want, type)) <= k::tolerance::kWarp);
      }
    }
    // A previous motion of another window is refused.
    Motion shifted = previous;
    shifted.area.x = 0;
    const auto refused =
        ops.warp_blend_poses(ta->tensor(), tb->tensor(), now.gpu(), &shifted, 0.25F, out->tensor());
    REQUIRE_FALSE(refused);
    CHECK(refused.error().code == RefusalCode::ShapeInvalid);
  }
}

TEST_CASE("KernelOps: analysis of a frame for the grade, against kernels/ref", "[vk_backend][kernels]") {
  TempDir dir("frame_stats");
  auto backend = make_backend(dir.path());
  KernelOps& ops = *backend->kernels();
  constexpr int w = 200, h = 120;
  k::RgbImage image = synthetic_rgb(w, h, 17);
  // Black bars of 12 rows and a skin tone, so that each count serves.
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const bool bar = y < 12 || y >= h - 12;
      const bool skin = !bar && x < 60 && y < 50;
      for (int c = 0; c < 3; ++c) {
        float& v = image.planes[static_cast<std::size_t>(c)].at(x, y);
        if (bar) v = 0.0F;
        if (skin) v = std::array{0.85F, 0.66F, 0.5F}[static_cast<std::size_t>(c)];
      }
    }
  }
  for (const TensorType type : {TensorType::F32, TensorType::F16}) {
    if (type == TensorType::F16 && !backend->profile().target.f16_storage) continue;
    const k::RgbImage kept = stored(image, type);
    auto t = rgb_tensor(*backend, w, h, type);
    write_tensor(*backend, t->tensor(), rgb_bytes(kept, type));
    for (const k::FrameTransfer transfer :
         {k::FrameTransfer::Sdr, k::FrameTransfer::Pq, k::FrameTransfer::Hlg}) {
      const auto counts = k::ref::frame_counts(kept, transfer);
      REQUIRE(counts);
      const k::FrameStats want = k::ref::frame_stats_of(*counts);
      const auto ticket = ops.frame_stats_start(t->tensor(), transfer);
      REQUIRE(ticket);
      std::optional<k::FrameStats> got;
      // A deadline in time, not a number of tries: 2000 tries of one millisecond were worth about 2 s, which
      // llvmpipe exceeds when it compiles the kernel at the first submission, on a loaded machine (three
      // tests at once under Arch in CI). A truly frozen GPU also exceeds the minute, and the test then fails.
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
      while (!got && std::chrono::steady_clock::now() < deadline) {
        auto taken = ops.frame_stats_take(*ticket);
        REQUIRE(taken);
        got = *taken;
        if (!got) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      REQUIRE(got);
      CHECK_FALSE(ops.frame_stats_take(*ticket));  // read back once
      CHECK(got->top == want.top);
      CHECK(got->bottom == want.bottom);
      CHECK(got->left == want.left);
      // A point can change bin on a pow rounding: the shares stay within a few points.
      const float point = 1.0F / (k::frame_stats::kGridW * k::frame_stats::kGridH);
      CHECK(std::abs(got->skin - want.skin) <= 2.0F * point);
      CHECK(std::abs(got->bright - want.bright) <= 4.0F * point);
      CHECK(std::abs(got->highlights - want.highlights) <= 4.0F * point);
      CHECK(std::abs(got->mean - want.mean) <= 1e-4F);
      CHECK(std::abs(got->chroma - want.chroma) <= 1e-4F);
      CHECK(std::abs(got->apl_nits - want.apl_nits) <= 1e-3F * std::max(want.apl_nits, 1.0F));
      CHECK(std::abs(got->maxrgb_mean_nits - want.maxrgb_mean_nits) <=
            1e-3F * std::max(want.maxrgb_mean_nits, 1.0F));
      // The histograms are compared cumulatively (displacement distance, in points × bins): a point that
      // pow's rounding moves into the neighbouring bin counts once, and not twice as in L1; a point that went
      // far counts as many times as it jumped bins. The PQ pow of the NVIDIA driver moves ~6 points by one
      // bin this way on the grid of histogram I (12.4 points in L1, 8 allowed).
      const auto moved = [](const auto& a, const auto& b) {
        float cumulative = 0.0F, sum = 0.0F;
        for (std::size_t i = 0; i < a.size(); ++i) {
          cumulative += a[i] - b[i];
          sum += std::abs(cumulative);
        }
        return sum;
      };
      const float maxrgb = moved(got->maxrgb_hist, want.maxrgb_hist);
      const float ictcp = moved(got->i_hist, want.i_hist);
      const float luma = moved(got->luma_hist, want.luma_hist);
      INFO("transfer " << static_cast<int>(transfer) << ", type " << static_cast<int>(type));
      CHECK(maxrgb <= 8.0F * point);
      CHECK(ictcp <= 8.0F * point);
      CHECK(luma <= 8.0F * point);
    }
  }
}
