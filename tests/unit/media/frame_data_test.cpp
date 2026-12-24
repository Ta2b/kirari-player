// Vulkan access to a decoded image: each submission follows the state recorded in the AVVkFrame (semaphore
// value, layout, queue), under its lock, as hwcontext_vulkan.h requires. An FFmpeg image on lavapipe, without
// decoding: the protocol does not depend on the codec.
#include <chrono>
#include <cstdint>
#include <future>
#include <optional>
#include <utility>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

extern "C" {
#include <libavutil/film_grain_params.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_vulkan.h>
#include <libavutil/pixdesc.h>
}

#include "media/frame_data.h"
#include "media/hw_device.h"

using namespace kirari::media;
using kirari::FrameMemory;
using kirari::RefusalCode;
using kirari::VulkanImageState;
using namespace std::chrono_literals;

namespace {

// An image from FFmpeg's Vulkan pool, with a single VkImage, or nothing if the device refuses it.
struct VulkanFrame {
  BufferPtr frames;
  FramePtr frame;
};

std::optional<VulkanFrame> vulkan_frame(AVBufferRef& device, AVPixelFormat sw_format) {
  BufferPtr frames(av_hwframe_ctx_alloc(&device));
  if (!frames) return std::nullopt;
  auto* context = reinterpret_cast<AVHWFramesContext*>(frames->data);
  context->format = AV_PIX_FMT_VULKAN;
  context->sw_format = sw_format;
  context->width = 64;
  context->height = 64;
  if (av_hwframe_ctx_init(frames.get()) < 0) return std::nullopt;
  FramePtr frame(av_frame_alloc());
  if (!frame || av_hwframe_get_buffer(frames.get(), frame.get(), 0) < 0) return std::nullopt;
  if (reinterpret_cast<const AVVkFrame*>(frame->data[0])->img[1] != VK_NULL_HANDLE) return std::nullopt;
  return VulkanFrame{std::move(frames), std::move(frame)};
}

// What playback's submission would do: signal the promised value, here from the host. Without this signal,
// FFmpeg would wait for the value forever when freeing its pool.
bool signal_from_host(const AVHWFramesContext& frames, VkSemaphore semaphore, std::uint64_t value) {
  const auto& device = *static_cast<const AVVulkanDeviceContext*>(frames.device_ctx->hwctx);
  const auto device_proc =
      reinterpret_cast<PFN_vkGetDeviceProcAddr>(device.get_proc_addr(device.inst, "vkGetDeviceProcAddr"));
  if (device_proc == nullptr) return false;
  const auto signal =
      reinterpret_cast<PFN_vkSignalSemaphore>(device_proc(device.act_dev, "vkSignalSemaphore"));
  if (signal == nullptr) return false;
  const VkSemaphoreSignalInfo info{
      .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, .semaphore = semaphore, .value = value};
  return signal(device.act_dev, &info) == VK_SUCCESS;
}

}  // namespace

TEST_CASE("frame_data: a host frame opens no Vulkan access", "[media][frame_data]") {
  FramePtr frame(av_frame_alloc());
  REQUIRE(frame);
  frame->format = AV_PIX_FMT_NV12;
  frame->width = 64;
  frame->height = 64;
  REQUIRE(av_frame_get_buffer(frame.get(), 0) == 0);
  auto decoded = to_decoded_frame(std::move(frame), 0, 40'000);
  REQUIRE(decoded);
  REQUIRE(decoded->data->memory() == FrameMemory::Host);
  auto access = decoded->data->begin_vulkan_access();
  REQUIRE_FALSE(access);
  CHECK(access.error().code == RefusalCode::FormatUnsupported);
  decoded->data->end_vulkan_access({}, true);  // without open access: nothing to return
}

TEST_CASE("frame_data: a picture beyond the bounds of a playable video is refused", "[media][frame_data]") {
  // The container announced a playable size; the stream changed it midway (a new SPS).
  FramePtr frame(av_frame_alloc());
  REQUIRE(frame);
  frame->format = AV_PIX_FMT_NV12;
  frame->width = 9000;
  frame->height = 600;
  REQUIRE(av_frame_get_buffer(frame.get(), 0) == 0);
  auto decoded = to_decoded_frame(std::move(frame), 0, 40'000);
  REQUIRE_FALSE(decoded);
  CHECK(decoded.error().code == RefusalCode::FormatUnsupported);
}

TEST_CASE("frame_data: Vulkan access follows the AVVkFrame state under its lock",
          "[media][frame_data][vulkan]") {
  auto device = open_hw_device(AV_CODEC_ID_HEVC, HwApi::Vulkan, DecoderOptions{});
  if (!device) SKIP("no Vulkan device: " << device.error().detail);
  std::optional<VulkanFrame> pooled = vulkan_frame(*device->device, AV_PIX_FMT_NV12);
  if (!pooled) pooled = vulkan_frame(*device->device, AV_PIX_FMT_RGBA);
  if (!pooled) SKIP("no Vulkan frame with a single VkImage on this device");

  auto* frames = reinterpret_cast<AVHWFramesContext*>(pooled->frames->data);
  auto* context = static_cast<AVVulkanFramesContext*>(frames->hwctx);
  AVVkFrame* image = reinterpret_cast<AVVkFrame*>(pooled->frame->data[0]);
  const std::uint64_t before = image->sem_value[0];
  // What the decoder would have left: a decode layout, recorded in the image.
  image->layout[0] = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

  auto decoded = to_decoded_frame(std::move(pooled->frame), 0, 40'000);
  REQUIRE(decoded);
  const kirari::FrameData& data = *decoded->data;
  REQUIRE(data.memory() == FrameMemory::Vulkan);

  auto access = data.begin_vulkan_access();
  REQUIRE(access);
  CHECK(access->semaphore == reinterpret_cast<std::uintptr_t>(image->sem[0]));
  CHECK(access->wait_value == before);
  CHECK(access->signal_value == before + 1);
  CHECK(access->state.layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
  CHECK(access->state.queue_family == image->queue_family[0]);

  // The image's lock stays held until end_vulkan_access: the decoder waits.
  auto decoder = std::async(std::launch::async, [&] {
    context->lock_frame(frames, image);
    const std::uint64_t seen = image->sem_value[0];
    context->unlock_frame(frames, image);
    return seen;
  });
  CHECK(decoder.wait_for(50ms) == std::future_status::timeout);

  data.end_vulkan_access({.layout = VK_IMAGE_LAYOUT_GENERAL, .queue_family = access->state.queue_family},
                         true);
  const bool signalled = signal_from_host(*frames, image->sem[0], access->signal_value);
  if (!signalled) image->sem_value[0] = before;  // otherwise freeing the pool would wait forever
  REQUIRE(signalled);
  CHECK(decoder.get() == before + 1);  // the decoder sees the value playback signals
  CHECK(image->layout[0] == VK_IMAGE_LAYOUT_GENERAL);

  // An abandoned submission changes nothing: no promised value ever signaled.
  auto abandoned = data.begin_vulkan_access();
  REQUIRE(abandoned);
  CHECK(abandoned->wait_value == before + 1);
  CHECK(abandoned->state.layout == VK_IMAGE_LAYOUT_GENERAL);
  data.end_vulkan_access(VulkanImageState{.layout = VK_IMAGE_LAYOUT_UNDEFINED}, false);
  CHECK(image->sem_value[0] == before + 1);
  CHECK(image->layout[0] == VK_IMAGE_LAYOUT_GENERAL);

  // A 12-bit Vulkan Video surface (P012) reaches the chain as P016 (F28-01), where the device makes one.
  if (std::optional<VulkanFrame> p012 = vulkan_frame(*device->device, AV_PIX_FMT_P012LE)) {
    auto twelve = to_decoded_frame(std::move(p012->frame), 0, 40'000);
    REQUIRE(twelve);
    CHECK(twelve->format == kirari::PixelFormat::P016);
    CHECK(twelve->data->memory() == FrameMemory::Vulkan);
  }
}

namespace {

// A 64x32 host image: luma as a gradient, Cb in two-column stripes (0 then full), Cr constant.
FramePtr host_frame(AVPixelFormat format, int bits) {
  FramePtr f(av_frame_alloc());
  f->width = 64;
  f->height = 32;
  f->format = format;
  REQUIRE(av_frame_get_buffer(f.get(), 0) == 0);
  const AVPixFmtDescriptor* desc = av_pix_fmt_desc_get(format);
  const int top = (1 << bits) - 1;
  for (int plane = 0; plane < 3; ++plane) {
    const int w = plane == 0 ? 64 : AV_CEIL_RSHIFT(64, desc->log2_chroma_w);
    const int h = plane == 0 ? 32 : AV_CEIL_RSHIFT(32, desc->log2_chroma_h);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const int value = plane == 0 ? (x * top) / 63 : plane == 1 ? ((x / 2) % 2 == 0 ? 0 : top) : top / 2;
        if (bits > 8) {
          reinterpret_cast<std::uint16_t*>(f->data[plane] + y * f->linesize[plane])[x] =
              static_cast<std::uint16_t>(value);
        } else {
          f->data[plane][y * f->linesize[plane] + x] = static_cast<std::uint8_t>(value);
        }
      }
  }
  return f;
}

}  // namespace

TEST_CASE("frame_data: 4:4:4, 4:2:2 and 12 bits become the 4:2:0 the chain reads", "[media][frame_data]") {
  struct Case {
    AVPixelFormat from;
    int bits;
    kirari::PixelFormat to;
  };
  const Case c = GENERATE(Case{AV_PIX_FMT_YUV444P, 8, kirari::PixelFormat::Yuv420p},
                          Case{AV_PIX_FMT_YUV444P10LE, 10, kirari::PixelFormat::Yuv420p10},
                          Case{AV_PIX_FMT_YUV422P10LE, 10, kirari::PixelFormat::Yuv420p10},
                          Case{AV_PIX_FMT_YUV420P12LE, 12, kirari::PixelFormat::Yuv420p10});
  CAPTURE(av_get_pix_fmt_name(c.from));
  for (int round = 0; round < 3; ++round) {  // the pool serves again from one image to the next
    FramePtr frame = host_frame(c.from, c.bits);
    frame->chroma_location = AVCHROMA_LOC_TOPLEFT;
    auto decoded = to_decoded_frame(std::move(frame), 1000, 40'000, {});
    REQUIRE(decoded);
    CHECK(decoded->format == c.to);
    CHECK(decoded->pts_us == 1000);
    const AVFrame* out = av_frame_of(*decoded->data);
    REQUIRE(out != nullptr);
    CHECK(out->width == 64);
    CHECK(out->height == 32);
    // 12 bits in 4:2:0: the chroma is not resampled, its siting stays.
    CHECK(out->chroma_location ==
          (c.from == AV_PIX_FMT_YUV420P12LE ? AVCHROMA_LOC_TOPLEFT : AVCHROMA_LOC_LEFT));
    const int out_bits = c.to == kirari::PixelFormat::Yuv420p ? 8 : 10;
    const auto luma = [&](int x) {
      return out_bits > 8 ? reinterpret_cast<const std::uint16_t*>(out->data[0] + 5 * out->linesize[0])[x]
                          : out->data[0][5 * out->linesize[0] + x];
    };
    CHECK(luma(0) == 0);
    CHECK(luma(63) == (1 << out_bits) - 1);
  }
}

TEST_CASE("frame_data: the chain that reads them keeps full 4:4:4 and 12 bits", "[media][frame_data]") {
  struct Case {
    AVPixelFormat from;
    int bits;
    kirari::PixelFormat to;
  };
  const Case c = GENERATE(Case{AV_PIX_FMT_YUV444P, 8, kirari::PixelFormat::Yuv444p16},
                          Case{AV_PIX_FMT_YUV444P10LE, 10, kirari::PixelFormat::Yuv444p16},
                          Case{AV_PIX_FMT_YUV444P12LE, 12, kirari::PixelFormat::Yuv444p16},
                          Case{AV_PIX_FMT_YUV420P12LE, 12, kirari::PixelFormat::P016},
                          Case{AV_PIX_FMT_YUV422P10LE, 10, kirari::PixelFormat::Yuv420p10});
  CAPTURE(av_get_pix_fmt_name(c.from));
  FramePtr frame = host_frame(c.from, c.bits);
  frame->chroma_location = AVCHROMA_LOC_TOPLEFT;
  auto decoded = to_decoded_frame(std::move(frame), 1000, 40'000, {}, true);
  REQUIRE(decoded);
  CHECK(decoded->format == c.to);
  const AVFrame* out = av_frame_of(*decoded->data);
  REQUIRE(out != nullptr);
  CHECK(out->width == 64);
  CHECK(out->height == 32);
  // 12 bits in 4:2:0: the chroma is not resampled, its siting stays.
  if (c.to == kirari::PixelFormat::P016) CHECK(out->chroma_location == AVCHROMA_LOC_TOPLEFT);
  if (c.to == kirari::PixelFormat::Yuv420p10) return;
  // The source code's black and white end up at both ends of the 16 bits, within one source code.
  const auto luma = [&](int x) {
    return reinterpret_cast<const std::uint16_t*>(out->data[0] + 5 * out->linesize[0])[x];
  };
  const int step = 1 << (16 - c.bits);
  CHECK(luma(0) == 0);
  CHECK(luma(63) >= 65536 - step);
  // 4:4:4: the chroma plane has the image's size.
  if (c.to == kirari::PixelFormat::Yuv444p16) CHECK(out->linesize[1] >= 2 * 64);
}

TEST_CASE("frame_data: a conversion for the chain leaves the grain its source's depth",
          "[media][frame_data][grain]") {
  struct Case {
    AVPixelFormat from;
    int bits;
  };
  const Case c = GENERATE(Case{AV_PIX_FMT_YUV444P, 8}, Case{AV_PIX_FMT_YUV444P10LE, 10},
                          Case{AV_PIX_FMT_YUV420P12LE, 12}, Case{AV_PIX_FMT_YUV420P10LE, 10});
  CAPTURE(av_get_pix_fmt_name(c.from));
  FramePtr frame = host_frame(c.from, c.bits);
  AVFilmGrainParams* params = av_film_grain_params_create_side_data(frame.get());
  REQUIRE(params != nullptr);
  params->type = AV_FILM_GRAIN_PARAMS_AV1;
  params->codec.aom.num_y_points = 1;
  params->codec.aom.y_points[0][1] = 20;
  const auto decoded = to_decoded_frame(std::move(frame), 0, 40'000, {}, true);
  REQUIRE(decoded);
  REQUIRE(decoded->grain);
  CHECK(decoded->grain->bit_depth == c.bits);
}

TEST_CASE("frame_data: host_422, 4:2:2 keeps its chroma and siting in 16 bits", "[media][frame_data]") {
  const int bits = GENERATE(8, 10, 12);
  const AVPixelFormat from = bits == 8    ? AV_PIX_FMT_YUV422P
                             : bits == 10 ? AV_PIX_FMT_YUV422P10LE
                                          : AV_PIX_FMT_YUV422P12LE;
  CAPTURE(bits);
  FramePtr frame = host_frame(from, bits);
  frame->chroma_location = AVCHROMA_LOC_TOPLEFT;
  auto decoded = to_decoded_frame(std::move(frame), 0, 40'000, {}, true, true);
  REQUIRE(decoded);
  CHECK(decoded->format == kirari::PixelFormat::Yuv422p16);
  const AVFrame* out = av_frame_of(*decoded->data);
  REQUIRE(out != nullptr);
  CHECK(out->chroma_location == AVCHROMA_LOC_TOPLEFT);  // nothing is resampled
  // Chroma at half width, full height: the Cb stripes remain, line after line.
  const int step = 1 << (16 - bits);
  for (const int y : {0, 31}) {
    const auto* cb = reinterpret_cast<const std::uint16_t*>(out->data[1] + y * out->linesize[1]);
    CHECK(cb[1] == 0);
    CHECK(cb[2] >= 65536 - step);
    CHECK(cb[3] >= 65536 - step);
    CHECK(cb[4] == 0);
  }
  // Without host_422 (Vulkan), the same source is reduced to 4:2:0 as before.
  auto reduced = to_decoded_frame(host_frame(from, bits), 0, 40'000, {}, true, false);
  REQUIRE(reduced);
  CHECK(reduced->format == (bits > 8 ? kirari::PixelFormat::Yuv420p10 : kirari::PixelFormat::Yuv420p));
}

TEST_CASE("frame_data: a format the chain does not read without full is converted", "[media][frame_data]") {
  // Native yuv444p16le without full_host_formats: brought back to 10-bit 4:2:0, never returned as is anymore.
  auto decoded = to_decoded_frame(host_frame(AV_PIX_FMT_YUV444P16LE, 16), 0, 40'000, {}, false);
  REQUIRE(decoded);
  CHECK(decoded->format == kirari::PixelFormat::Yuv420p10);
  auto kept = to_decoded_frame(host_frame(AV_PIX_FMT_YUV444P16LE, 16), 0, 40'000, {}, true);
  REQUIRE(kept);
  CHECK(kept->format == kirari::PixelFormat::Yuv444p16);
}

// A chroma ramp in width: any normalized filter returns it as is, at the position where it sets its points.
// On the left, point j of the reduced chroma equals that of column 2j; at the center, it would equal the
// average of columns 2j and 2j+1, half a step higher.
TEST_CASE("frame_data: reduced chroma is sited left, as the frame says", "[media][frame_data]") {
  const AVPixelFormat from = GENERATE(AV_PIX_FMT_YUV444P10LE, AV_PIX_FMT_YUV422P10LE);
  CAPTURE(av_get_pix_fmt_name(from));
  FramePtr frame = host_frame(from, 10);
  const bool wide = from == AV_PIX_FMT_YUV444P10LE;
  constexpr int kStep = 8;  // codes per luma column
  for (int y = 0; y < 32; ++y) {
    auto* row = reinterpret_cast<std::uint16_t*>(frame->data[1] + y * frame->linesize[1]);
    for (int x = 0; x < (wide ? 64 : 32); ++x)
      row[x] = static_cast<std::uint16_t>(200 + kStep * (wide ? x : 2 * x));
  }
  auto decoded = to_decoded_frame(std::move(frame), 0, 40'000, {});
  REQUIRE(decoded);
  REQUIRE(decoded->format == kirari::PixelFormat::Yuv420p10);
  CHECK(decoded->color.siting == kirari::ChromaSiting::Left);
  const AVFrame* out = av_frame_of(*decoded->data);
  const auto* row = reinterpret_cast<const std::uint16_t*>(out->data[1] + 8 * out->linesize[1]);
  for (const int j : {8, 16, 24}) {
    CAPTURE(j);
    CHECK(std::abs(static_cast<int>(row[j]) - (200 + kStep * 2 * j)) <= 1);
  }
}

TEST_CASE("frame_data: yuvj444p (full range) comes out in limited range", "[media][frame_data]") {
  FramePtr frame = host_frame(AV_PIX_FMT_YUVJ444P, 8);
  auto decoded = to_decoded_frame(std::move(frame), 0, 40'000, {});
  REQUIRE(decoded);
  CHECK(decoded->format == kirari::PixelFormat::Yuv420p);
  CHECK(decoded->color.range == kirari::ColorRange::Limited);
  const AVFrame* out = av_frame_of(*decoded->data);
  CHECK(out->data[0][5 * out->linesize[0]] == 16);
  CHECK(out->data[0][5 * out->linesize[0] + 63] == 235);
}

// An out-of-vocabulary color tag on a single image takes the last valid color instead of refusing the image,
// which would stop playback.
TEST_CASE("frame_data: a refused transfer tag takes back the last valid color", "[media][frame_data]") {
  auto good = to_decoded_frame(host_frame(AV_PIX_FMT_YUV420P, 8), 0, 40'000, {});
  REQUIRE(good);
  FramePtr odd = host_frame(AV_PIX_FMT_YUV420P, 8);
  odd->color_trc = AVCOL_TRC_SMPTE428;  // digital cinema curve: outside the vocabulary
  FramePtr again = host_frame(AV_PIX_FMT_YUV420P, 8);
  again->color_trc = AVCOL_TRC_SMPTE428;
  CHECK_FALSE(to_decoded_frame(std::move(odd), 0, 40'000, {}));
  bool used = false;
  auto kept = to_decoded_frame(std::move(again), 0, 40'000, {}, false, false, &good->color, &used);
  REQUIRE(kept);
  CHECK(used);
  CHECK(kept->color.transfer == good->color.transfer);
  CHECK(kept->color.matrix == good->color.matrix);
}

TEST_CASE("frame_data: a 12-bit 4:2:0 surface (P012) is read as P016, without conversion (F28-01)",
          "[media][frame_data]") {
  // What D3D11VA and VA-API copy to host memory for a 12-bit HEVC: the chain reading P016 takes it as it is.
  FramePtr frame(av_frame_alloc());
  frame->format = AV_PIX_FMT_P012LE;
  frame->width = 64;
  frame->height = 32;
  REQUIRE(av_frame_get_buffer(frame.get(), 0) == 0);
  const std::uint8_t* luma = frame->data[0];
  auto decoded = to_decoded_frame(std::move(frame), 0, 40'000, {}, true);
  REQUIRE(decoded);
  CHECK(decoded->format == kirari::PixelFormat::P016);
  const AVFrame* out = av_frame_of(*decoded->data);
  REQUIRE(out != nullptr);
  CHECK(out->format == AV_PIX_FMT_P012LE);
  CHECK(out->data[0] == luma);
}

TEST_CASE("frame_data: GPU formats read in place, the others go to software decoding (F28-01, F28-03)",
          "[media][frame_data]") {
  for (const FrameMemory memory : {FrameMemory::Cuda, FrameMemory::Vulkan}) {
    CAPTURE(static_cast<int>(memory));
    CHECK(device_format_readable(memory, AV_PIX_FMT_NV12));
    CHECK(device_format_readable(memory, AV_PIX_FMT_P010LE));
    CHECK(device_format_readable(memory, AV_PIX_FMT_P012LE));
    CHECK(device_format_readable(memory, AV_PIX_FMT_P016LE));
    // 4:2:2 and 4:4:4 surfaces of NVDEC and Vulkan Video: no GPU conversion.
    CHECK_FALSE(device_format_readable(memory, AV_PIX_FMT_NV16));
    CHECK_FALSE(device_format_readable(memory, AV_PIX_FMT_P210LE));
    CHECK_FALSE(device_format_readable(memory, AV_PIX_FMT_NV24));
    CHECK_FALSE(device_format_readable(memory, AV_PIX_FMT_P410LE));
    CHECK_FALSE(device_format_readable(memory, AV_PIX_FMT_YUV444P10LE));
  }
  // Vulkan ingestion also reads the planar formats of the compute decoders; CUDA ingestion does not.
  CHECK(device_format_readable(FrameMemory::Vulkan, AV_PIX_FMT_YUV420P));
  CHECK(device_format_readable(FrameMemory::Vulkan, AV_PIX_FMT_YUV444P16LE));
  CHECK_FALSE(device_format_readable(FrameMemory::Cuda, AV_PIX_FMT_YUV420P));
  CHECK_FALSE(device_format_readable(FrameMemory::Cuda, AV_PIX_FMT_YUV444P16LE));
  // Copied to host memory before the chain: converted there.
  CHECK(device_format_readable(FrameMemory::VaApi, AV_PIX_FMT_P012LE));
}

TEST_CASE("frame_data: a gray (monochrome) frame becomes 4:2:0 with neutral chroma (F28-06)",
          "[media][frame_data]") {
  const bool full = GENERATE(false, true);
  const bool deep = GENERATE(false, true);
  CAPTURE(full, deep);
  FramePtr frame(av_frame_alloc());
  frame->format = deep ? AV_PIX_FMT_GRAY10LE : AV_PIX_FMT_GRAY8;
  frame->width = 64;
  frame->height = 32;
  REQUIRE(av_frame_get_buffer(frame.get(), 0) == 0);
  for (int y = 0; y < 32; ++y)
    for (int x = 0; x < 64; ++x) {
      if (deep) {
        reinterpret_cast<std::uint16_t*>(frame->data[0] + y * frame->linesize[0])[x] = 600;
      } else {
        frame->data[0][y * frame->linesize[0] + x] = 150;
      }
    }
  auto decoded = to_decoded_frame(std::move(frame), 0, 40'000, {}, full);
  REQUIRE(decoded);
  CHECK(decoded->format == (deep ? kirari::PixelFormat::Yuv420p10 : kirari::PixelFormat::Yuv420p));
  const AVFrame* out = av_frame_of(*decoded->data);
  REQUIRE(out != nullptr);
  if (deep) {
    CHECK(reinterpret_cast<const std::uint16_t*>(out->data[0] + 5 * out->linesize[0])[7] == 600);
    CHECK(reinterpret_cast<const std::uint16_t*>(out->data[1] + 5 * out->linesize[1])[7] == 512);
  } else {
    CHECK(out->data[0][5 * out->linesize[0] + 7] == 150);
    CHECK(out->data[1][5 * out->linesize[1] + 7] == 128);
    CHECK(out->data[2][5 * out->linesize[2] + 7] == 128);
  }
}
