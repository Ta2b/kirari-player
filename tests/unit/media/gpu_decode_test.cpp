// Real hardware decoding on an NVIDIA GPU: NVDEC in the primary context of the
// device chosen by UUID, and Vulkan Video. The clips come from FFmpeg's NVENC
// encoders, written by the test; without an NVIDIA GPU (CI, lavapipe), each test
// SKIPs with its reason. On an NVIDIA machine: ctest -R 'NVDEC|Vulkan Video'.
//
// Sanitizers on an RTX card:
// - ASan reserves the address space the CUDA driver wants for its UVM: cuInit then
//   returns error 2 and these tests SKIP. ASAN_OPTIONS=protect_shadow_gap=0 is needed.
// - NVIDIA libraries are unloaded before exit: the Vulkan ICD (libnvidia-glcore…) by
//   the Vulkan loader when the last VkInstance is destroyed, libnvidia-encode and
//   libnvcuvid by FFmpeg when the encoder or decoder closes. Their internal leaks
//   become "<unknown module>", which no line of tools/ci/lsan.supp reaches (3231 bytes
//   in 69 allocations under Vulkan's av_hwdevice_ctx_create and under NVENC's
//   avcodec_open2). On an RTX card, these tests and the [vulkan] tests (their name says
//   NVDEC or Vulkan) therefore run with detect_leaks=0, the rest of media with leaks:
//     env ASAN_OPTIONS=protect_shadow_gap=0 ctest --preset linux-prefix-asan
//       -R '^media: ' -E 'NVDEC|Vulkan'
//     env ASAN_OPTIONS=detect_leaks=0:protect_shadow_gap=0 ctest --preset
//       linux-prefix-asan -R '^media: .*(NVDEC|Vulkan)'
//   The leaks of the [vulkan] tests are checked on lavapipe (with-lavapipe, CI).
#include <bit>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "media/ffmpeg_cuda_types.h"

extern "C" {
#include <libavutil/frame.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_cuda.h>
}

#include "clips.h"
#include "media/av_util.h"
#include "media/cuda_driver.h"
#include "media/demuxer.h"
#include "media/frame_data.h"
#include "media/hw_device.h"
#include "media/video_decoder.h"

using namespace kirari::media;
using kirari::DecodedFrame;
using kirari::FrameMemory;
using kirari::PixelFormat;

namespace {

constexpr int kFrames = 36;  // flat_luma(35) = 242: the uniform luma fits in 8 bits

struct Cuda {
  std::shared_ptr<CudaDriver> driver;
  CudaUuid uuid{};  // device with ordinal 0
};

// Driver and first CUDA device, or SKIP.
Cuda require_cuda() {
  auto driver = CudaDriver::load();
  if (!driver) SKIP("pas de pilote CUDA : " << driver.error().detail);
  auto uuids = (*driver)->uuids();
  REQUIRE(uuids.has_value());
  if (uuids->empty()) SKIP("aucun appareil CUDA");
  return Cuda{.driver = std::move(*driver), .uuid = uuids->front()};
}

struct Decoded {
  std::vector<DecodedFrame> frames;
  HwApi api = HwApi::Software;
  std::vector<Attempt> rejected;
  int surfaces = 0;
};

// Decodes the whole clip; the decoder is destroyed before returning, the images stay.
Decoded decode(const std::filesystem::path& clip, const DecoderOptions& options) {
  auto demuxer = Demuxer::open(clip);
  REQUIRE(demuxer.has_value());
  auto decoder = VideoDecoder::open(demuxer->tracks()[0], options);
  INFO((decoder ? std::string() : decoder.error().detail));
  REQUIRE(decoder.has_value());
  Decoded out;
  while (!decoder->drained()) {
    auto frame = decoder->receive();
    INFO((frame ? std::string() : frame.error().detail));
    REQUIRE(frame.has_value());
    if (*frame) {
      out.frames.push_back(std::move(**frame));
      continue;
    }
    if (decoder->drained()) break;
    auto packet = demuxer->read();
    REQUIRE(packet.has_value());
    if (!*packet) {
      REQUIRE(decoder->send_end());
    } else if ((*packet)->track == 0) {
      REQUIRE(decoder->send(**packet));
    }
  }
  out.api = decoder->api();
  out.rejected.assign(decoder->rejected().begin(), decoder->rejected().end());
  out.surfaces = decoder->hw_surfaces();
  return out;
}

// Luma at the center, read back into host memory by FFmpeg (CUDA or Vulkan copy).
int center_luma(const DecodedFrame& frame) {
  const AVFrame* gpu = av_frame_of(*frame.data);
  REQUIRE(gpu != nullptr);
  FramePtr host(av_frame_alloc());
  REQUIRE(host);
  REQUIRE(av_hwframe_transfer_data(host.get(), gpu, 0) >= 0);
  const int x = frame.width / 2;
  const int y = frame.height / 2;
  return host->data[0][static_cast<std::ptrdiff_t>(y) * host->linesize[0] + x];
}

// Each image has its uniform luma and its pts, in order.
void check_content(const std::vector<DecodedFrame>& frames) {
  REQUIRE(frames.size() == static_cast<std::size_t>(kFrames));
  for (std::size_t n = 0; n < frames.size(); ++n) {
    INFO("image " << n);
    CHECK(frames[n].pts_us == static_cast<std::int64_t>(n) * test::kFrameUs);
    CHECK(test::frame_of_flat_luma(center_luma(frames[n])) == static_cast<int>(n));
  }
}

}  // namespace

TEST_CASE("NVDEC : contexte primaire de l'appareil choisi par UUID, flux de copie non bloquant",
          "[media][hw][nvidia]") {
  const Cuda cuda = require_cuda();
  auto hw = open_hw_device(AV_CODEC_ID_H264, HwApi::Cuda, {.render_device = cuda.uuid});
  INFO((hw ? std::string() : hw.error().detail));
  REQUIRE(hw.has_value());
  REQUIRE(hw->device);
  REQUIRE(hw->stream);
  const auto& context = *reinterpret_cast<const AVHWDeviceContext*>(hw->device->data);
  REQUIRE(context.type == AV_HWDEVICE_TYPE_CUDA);
  const auto& device = *static_cast<const AVCUDADeviceContext*>(context.hwctx);
  auto primary = cuda.driver->primary_context(0);
  REQUIRE(primary.has_value());
  CHECK(std::bit_cast<std::uintptr_t>(device.cuda_ctx) == *primary);  // AV_CUDA_USE_PRIMARY_CONTEXT
  CHECK(device.stream != nullptr);                                    // ours, not stream 0

  CudaUuid other = cuda.uuid;
  other[15] = static_cast<std::uint8_t>(other[15] ^ 0xFFU);
  auto mismatch = open_hw_device(AV_CODEC_ID_H264, HwApi::Cuda, {.render_device = other});
  REQUIRE_FALSE(mismatch);
  CHECK(mismatch.error().detail.find("UUID") != std::string::npos);
}

TEST_CASE("NVDEC : les événements de fin de copie reviennent au pool du flux", "[media][hw][nvidia]") {
  const Cuda cuda = require_cuda();
  auto primary = cuda.driver->retain_primary(0);
  REQUIRE(primary.has_value());
  auto stream = cuda.driver->create_stream(primary->context);
  REQUIRE(stream.has_value());
  {
    auto pool = cuda.driver->event_pool(primary->context);
    {
      auto first = cuda.driver->record(pool, *stream);
      REQUIRE(first.has_value());
      CHECK(first->handle != 0);
    }
    // Returned with its last copy, the event is taken back: three held at the same time create two.
    std::vector<ReadyEvent> held;
    for (int i = 0; i < 3; ++i) {
      auto event = cuda.driver->record(pool, *stream);
      REQUIRE(event.has_value());
      held.push_back(std::move(*event));
    }
    CHECK(CudaDriver::created(*pool) == 3);
    CHECK(held[0].handle != held[1].handle);
    CHECK(held[1].handle != held[2].handle);
    held.clear();
    auto again = cuda.driver->record(pool, *stream);
    REQUIRE(again.has_value());
    CHECK(CudaDriver::created(*pool) == 3);
    REQUIRE(cuda.driver->synchronize(primary->context, *stream));
    pool.reset();  // the image still holds its own: the pool lives until it goes
  }
  cuda.driver->destroy_stream(primary->context, *stream);
}

TEST_CASE("NVDEC : H.264, HEVC et AV1 en mémoire CUDA, pas de ligne et plans cohérents",
          "[media][decoder][nvidia]") {
  const std::string encoder = GENERATE("h264_nvenc", "hevc_nvenc", "av1_nvenc");
  INFO(encoder);
  const Cuda cuda = require_cuda();
  const auto clip = test::require_gpu_clip(test::gpu_clip(encoder));
  const Decoded decoded = decode(clip, {.attempts = {HwApi::Cuda}, .render_device = cuda.uuid});
  CHECK(decoded.api == HwApi::Cuda);
  CHECK(decoded.rejected.empty());
  REQUIRE(decoded.frames.size() == static_cast<std::size_t>(kFrames));
  for (const DecodedFrame& frame : decoded.frames) {
    const AVFrame* av = av_frame_of(*frame.data);
    REQUIRE(av != nullptr);
    CHECK(frame.data->memory() == FrameMemory::Cuda);
    CHECK(frame.format == PixelFormat::Nv12);
    CHECK(frame.width == 256);
    CHECK(frame.height == 144);  // cropped: the macroblocks cover 160 lines
    REQUIRE(frame.data->plane_count() == 2);
    CHECK(frame.data->host_plane(0).empty());
    CHECK(frame.data->native_plane(0) == reinterpret_cast<std::uintptr_t>(av->data[0]));
    CHECK(frame.data->native_plane(1) == reinterpret_cast<std::uintptr_t>(av->data[1]));
    CHECK(frame.data->native_pitch(0) == static_cast<std::size_t>(av->linesize[0]));
    CHECK(frame.data->native_pitch(0) >= 256);
    CHECK(frame.data->native_pitch(1) == frame.data->native_pitch(0));  // NV12: interleaved chroma
    CHECK(frame.data->native_pitch(2) == 0);
    // The chroma follows the luma in the same allocation, after at least the visible lines.
    CHECK(frame.data->native_plane(1) >= frame.data->native_plane(0) + frame.data->native_pitch(0) * 144);
    CHECK(frame.data->ready_event() != 0);  // end-of-copy CUevent
    CHECK(frame.data->ready_value() == 0);
  }
  check_content(decoded.frames);
}

TEST_CASE("NVDEC : extra_hw_frames agrandit le pool, les images tenues survivent au décodeur",
          "[media][decoder][nvidia]") {
  const Cuda cuda = require_cuda();
  const auto clip = test::require_gpu_clip(test::gpu_clip("h264_nvenc"));
  const Decoded none =
      decode(clip, {.attempts = {HwApi::Cuda}, .render_device = cuda.uuid, .extra_hw_frames = 0});
  const Decoded more =
      decode(clip, {.attempts = {HwApi::Cuda}, .render_device = cuda.uuid, .extra_hw_frames = 8});
  CHECK(none.surfaces > 0);
  CHECK(more.surfaces == none.surfaces + 8);
  // Safety copy (not AV_HWACCEL_FLAG_UNSAFE_OUTPUT): each image leaves the NVDEC surface through a copy into
  // an image of the CUDA pool, allocated on demand (nvdec.c). The 36 images, held together, exceed the decode
  // surfaces (32 at most); none is rewritten, even once the decoder is destroyed.
  REQUIRE(more.frames.size() > 32);
  REQUIRE(more.frames.size() > static_cast<std::size_t>(more.surfaces));
  check_content(more.frames);
}

TEST_CASE("NVDEC : surfaces directes, les images tenues gardent leur contenu", "[media][decoder][nvidia]") {
  const Cuda cuda = require_cuda();
  const auto clip = test::require_gpu_clip(test::gpu_clip("h264_nvenc"));
  constexpr int kHeld = 18;  // app::play::kHeldDecodedFrames
  auto demuxer = Demuxer::open(clip);
  REQUIRE(demuxer.has_value());
  auto decoder =
      VideoDecoder::open(demuxer->tracks()[0],
                         {.attempts = {HwApi::Cuda}, .render_device = cuda.uuid, .direct_surfaces = kHeld});
  INFO((decoder ? std::string() : decoder.error().detail));
  REQUIRE(decoder.has_value());
  CHECK(decoder->direct_surfaces());
  // The downstream holds kHeld images at once, the oldest checked then returned: decoding continues without
  // running out of output surfaces, and no held image is rewritten.
  std::deque<DecodedFrame> held;
  int checked = 0;
  const auto check_oldest = [&] {
    INFO("image " << checked);
    // Without copy: the image carries the unmapping of its surface (nvdec.c, frame->buf[1]).
    CHECK(av_frame_of(*held.front().data)->buf[1] != nullptr);
    CHECK(held.front().pts_us == static_cast<std::int64_t>(checked) * test::kFrameUs);
    CHECK(test::frame_of_flat_luma(center_luma(held.front())) == checked);
    held.pop_front();
    ++checked;
  };
  while (!decoder->drained()) {
    auto frame = decoder->receive();
    INFO((frame ? std::string() : frame.error().detail));
    REQUIRE(frame.has_value());
    if (*frame) {
      held.push_back(std::move(**frame));
      if (held.size() > static_cast<std::size_t>(kHeld)) check_oldest();
      continue;
    }
    if (decoder->drained()) break;
    auto packet = demuxer->read();
    REQUIRE(packet.has_value());
    if (!*packet) {
      REQUIRE(decoder->send_end());
    } else if ((*packet)->track == 0) {
      REQUIRE(decoder->send(**packet));
    }
  }
  CHECK(decoder->hw_surfaces() >= kHeld);
  CHECK(decoder->data_errors() == 0);
  while (!held.empty()) check_oldest();
  CHECK(checked == kFrames);
}

TEST_CASE("Vulkan Video : H.264, HEVC et AV1 décodés sur la file vidéo du GPU", "[media][decoder][nvidia]") {
  const std::string encoder = GENERATE("h264_nvenc", "hevc_nvenc", "av1_nvenc");
  INFO(encoder);
  const auto clip = test::require_gpu_clip(test::gpu_clip(encoder));
  const Decoded decoded = decode(clip, {.attempts = {HwApi::Vulkan, HwApi::Software}});
  if (decoded.api != HwApi::Vulkan) {
    REQUIRE_FALSE(decoded.rejected.empty());
    SKIP("pas de décodage Vulkan Video ici : " << decoded.rejected.front().why.detail);
  }
  CHECK(decoded.rejected.empty());
  REQUIRE(decoded.frames.size() == static_cast<std::size_t>(kFrames));
  for (const DecodedFrame& frame : decoded.frames) {
    CHECK(frame.data->memory() == FrameMemory::Vulkan);
    CHECK(frame.format == PixelFormat::Nv12);
    CHECK(frame.height == 144);
    REQUIRE(frame.data->plane_count() == 1);  // a multiplane VkImage
    CHECK(frame.data->native_plane(0) != 0);
    CHECK(frame.data->native_pitch(0) == 0);  // disposition opaque
    CHECK(frame.data->ready_event() != 0);    // the AVVkFrame's timeline semaphore
    CHECK(frame.data->ready_value() > 0);
    // Read protocol of the AVVkFrame: same semaphore, value at least that of the delivery. Without a
    // submission, the image keeps its value (the lock is released before check_content's readback, which
    // takes it too).
    auto access = frame.data->begin_vulkan_access();
    REQUIRE(access.has_value());
    CHECK(access->semaphore == frame.data->ready_event());
    CHECK(access->wait_value >= frame.data->ready_value());
    CHECK(access->signal_value == access->wait_value + 1);
    frame.data->end_vulkan_access(access->state, false);
    auto again = frame.data->begin_vulkan_access();
    REQUIRE(again.has_value());
    CHECK(again->wait_value == access->wait_value);
    frame.data->end_vulkan_access(again->state, false);
  }
  check_content(decoded.frames);
}
