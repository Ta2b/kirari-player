// Hardware paths that can run here: named refusals without a CUDA driver, Vulkan device on lavapipe, device
// shared by another module.
#include <catch2/catch_test_macros.hpp>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/avstring.h>
#include <libavutil/hwcontext.h>
#include <libavutil/hwcontext_vulkan.h>
}

#include "av/input_whitelist.h"
#include "media/cuda_driver.h"
#include "media/hw_device.h"

using namespace kirari::media;
using kirari::RefusalCode;

namespace {

// HEVC has a Vulkan hwaccel in this FFmpeg build.
constexpr AVCodecID kVulkanCodec = AV_CODEC_ID_HEVC;

class SharedDevice final : public HwDeviceSource {
 public:
  SharedDevice(HwApi api, AVBufferRef* device) : api_(api), device_(device) {}
  AVBufferRef* device(HwApi api) const override { return api == api_ ? av_buffer_ref(device_) : nullptr; }

 private:
  HwApi api_;
  AVBufferRef* device_;
};

}  // namespace

TEST_CASE("hw: without a CUDA driver, loading is a named refusal", "[media][hw]") {
  auto driver = CudaDriver::load();
  if (driver) SKIP("CUDA driver present: refusal path not exercised");
  CHECK(driver.error().code == RefusalCode::HwDecodeUnavailable);
  CHECK_FALSE(driver.error().detail.empty());
}

TEST_CASE("hw: CUDA requires the renderer's UUID", "[media][hw]") {
  auto device = open_hw_device(AV_CODEC_ID_HEVC, HwApi::Cuda, DecoderOptions{});
  REQUIRE_FALSE(device);
  CHECK(device.error().code == RefusalCode::HwDecodeUnavailable);
#if defined(__APPLE__)
  // FFmpeg has no NVDEC under macOS: the API is set aside before the device, as in the next case.
  CHECK(device.error().detail.find("decoder accepts") != std::string::npos);
#else
  CHECK(device.error().detail.find("UUID") != std::string::npos);
#endif
}

TEST_CASE("hw: each codec NVDEC reads has its decoder in FFmpeg, and the list of decoders lets it open",
          "[media][hw]") {
  if (avcodec_find_decoder_by_name("h264_cuvid") == nullptr) SKIP("FFmpeg built without NVDEC");
  for (const AVCodecID codec :
       {AV_CODEC_ID_H264, AV_CODEC_ID_HEVC, AV_CODEC_ID_AV1, AV_CODEC_ID_VP8, AV_CODEC_ID_VP9,
        AV_CODEC_ID_MPEG1VIDEO, AV_CODEC_ID_MPEG2VIDEO, AV_CODEC_ID_MPEG4, AV_CODEC_ID_VC1}) {
    INFO(avcodec_get_name(codec));
    const AVCodec* decoder = cuvid_decoder(codec);
    CHECK(decoder != nullptr);
    if (decoder == nullptr) continue;
    CHECK(decoder->id == codec);
    CHECK(av_match_list(decoder->name, kirari::av::kAllowedDecoders, ',') > 0);
  }
  CHECK(cuvid_decoder(AV_CODEC_ID_FFV1) == nullptr);
}

TEST_CASE("hw: an API without a decoder for this codec is discarded before any device", "[media][hw]") {
  auto device = open_hw_device(AV_CODEC_ID_FFV1, HwApi::Vaapi, DecoderOptions{});
  REQUIRE_FALSE(device);
  CHECK(device.error().code == RefusalCode::HwDecodeUnavailable);
  CHECK(device.error().detail.starts_with("vaapi"));
  auto software = open_hw_device(AV_CODEC_ID_HEVC, HwApi::Software, DecoderOptions{});
  REQUIRE_FALSE(software);
}

TEST_CASE("hw: Vulkan device chosen by the renderer's UUID (lavapipe)", "[media][hw][vulkan]") {
  auto any = open_hw_device(kVulkanCodec, HwApi::Vulkan, DecoderOptions{});
  if (!any) SKIP("no Vulkan device: " << any.error().detail);
  REQUIRE(any->device);
  CHECK(any->format == AV_PIX_FMT_VULKAN);
  const std::optional<DeviceUuid> uuid = vulkan_device_uuid(*any->device);
  REQUIRE(uuid.has_value());

  auto same = open_hw_device(kVulkanCodec, HwApi::Vulkan, {.render_device = uuid});
  REQUIRE(same.has_value());
  CHECK(vulkan_device_uuid(*same->device) == uuid);

  DeviceUuid other = *uuid;
  other[0] = static_cast<std::uint8_t>(other[0] ^ 0xFFU);
  auto mismatch = open_hw_device(kVulkanCodec, HwApi::Vulkan, {.render_device = other});
  REQUIRE_FALSE(mismatch);
  CHECK(mismatch.error().code == RefusalCode::HwDecodeUnavailable);
  CHECK(mismatch.error().detail.find("UUID") != std::string::npos);
}

TEST_CASE("hw: a shared Vulkan device is taken as is, one of another type is refused",
          "[media][hw][vulkan]") {
  auto created = open_hw_device(kVulkanCodec, HwApi::Vulkan, DecoderOptions{});
  if (!created) SKIP("no Vulkan device: " << created.error().detail);

  const SharedDevice shared(HwApi::Vulkan, created->device.get());
  auto reused = open_hw_device(kVulkanCodec, HwApi::Vulkan, {.devices = &shared});
  REQUIRE(reused.has_value());
  CHECK(reused->device->data == created->device->data);
  CHECK_FALSE(reused->stream);

  const SharedDevice wrong(HwApi::Cuda, created->device.get());  // a Vulkan presented as CUDA
  auto refused = open_hw_device(kVulkanCodec, HwApi::Cuda, {.devices = &wrong});
  REQUIRE_FALSE(refused);
  CHECK(refused.error().detail.find("another type") != std::string::npos);
}

TEST_CASE("hw: Vulkan Video requires a device queue that decodes the codec", "[media][hw]") {
  // A shared device where only the queues are set: the check only reads them.
  BufferPtr device(av_hwdevice_ctx_alloc(AV_HWDEVICE_TYPE_VULKAN));
  if (!device) SKIP("FFmpeg without Vulkan");
  auto& ctx = *reinterpret_cast<AVHWDeviceContext*>(device->data);
  auto& vk = *static_cast<AVVulkanDeviceContext*>(ctx.hwctx);
  vk.nb_qf = 1;
  vk.qf[0] = AVVulkanDeviceQueueFamily{
      .idx = 0, .num = 1, .flags = VK_QUEUE_COMPUTE_BIT, .video_caps = VK_VIDEO_CODEC_OPERATION_NONE_KHR};
  auto none = vulkan_decode_queue(*device, AV_CODEC_ID_HEVC);
  REQUIRE_FALSE(none);
  CHECK(none.error().code == RefusalCode::HwDecodeUnavailable);
  CHECK(vulkan_decode_queue(*device, AV_CODEC_ID_FFV1).has_value());  // compute shaders

  vk.nb_qf = 2;
  vk.qf[1] = AVVulkanDeviceQueueFamily{.idx = 3,
                                       .num = 1,
                                       .flags = VK_QUEUE_VIDEO_DECODE_BIT_KHR,
                                       .video_caps = VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR};
  CHECK(vulkan_decode_queue(*device, AV_CODEC_ID_H264).has_value());
  CHECK_FALSE(vulkan_decode_queue(*device, AV_CODEC_ID_HEVC).has_value());
}

TEST_CASE("hw: by default Vulkan only decodes Vulkan Video codecs", "[media][hw]") {
  CHECK(is_vulkan_video_codec(AV_CODEC_ID_H264));
  CHECK(is_vulkan_video_codec(AV_CODEC_ID_HEVC));
  CHECK(is_vulkan_video_codec(AV_CODEC_ID_AV1));
  CHECK(is_vulkan_video_codec(AV_CODEC_ID_VP9));
  CHECK_FALSE(is_vulkan_video_codec(AV_CODEC_ID_FFV1));
  CHECK_FALSE(is_vulkan_video_codec(AV_CODEC_ID_PRORES));
  CHECK_FALSE(is_vulkan_video_codec(AV_CODEC_ID_MPEG4));
  // Refused before any device, with or without ffv1_vulkan in this build.
  for (const AVCodecID codec : {AV_CODEC_ID_FFV1, AV_CODEC_ID_PRORES, AV_CODEC_ID_DPX}) {
    auto refused = open_hw_device(codec, HwApi::Vulkan, DecoderOptions{});
    REQUIRE_FALSE(refused);
    CHECK(refused.error().code == RefusalCode::HwDecodeUnavailable);
    CHECK(refused.error().detail.starts_with("vulkan"));
    CHECK(refused.error().detail.find("vulkan_compute") != std::string::npos);
  }
  // With the option, the search continues: a codec without a Vulkan hwaccel is still refused otherwise.
  auto mpeg4 = open_hw_device(AV_CODEC_ID_MPEG4, HwApi::Vulkan, {.vulkan_compute = true});
  REQUIRE_FALSE(mpeg4);
  CHECK(mpeg4.error().code == RefusalCode::HwDecodeUnavailable);
}

TEST_CASE("hw: API names", "[media][hw]") {
  CHECK(name(HwApi::Cuda) == "cuda");
  CHECK(name(HwApi::D3d11va) == "d3d11va");
  CHECK(name(HwApi::Software) == "software");
}
