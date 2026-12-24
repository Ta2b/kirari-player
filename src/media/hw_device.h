// Hardware decoding devices: codec configuration, creation of the FFmpeg context per API, CUDA decode stream.
// Internal to the module.
#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <optional>

#include "core/types.h"
#include "media/av_util.h"
#include "media/cuda_driver.h"
#include "media/hw_api.h"

namespace kirari::media {

// Non-blocking CUDA stream set in AVCUDADeviceContext::stream: NVDEC's safety copy happens there. Removed
// from the context, then destroyed, with the object.
class CudaDecodeStream {
 public:
  static std::expected<std::unique_ptr<CudaDecodeStream>, Refusal> attach(std::shared_ptr<CudaDriver> driver,
                                                                          AVBufferRef& device);
  ~CudaDecodeStream();
  CudaDecodeStream(const CudaDecodeStream&) = delete;
  CudaDecodeStream& operator=(const CudaDecodeStream&) = delete;

  // End-of-copy event, to set on each image: taken from the stream's pool, returned by the image's last copy.
  std::expected<ReadyEvent, Refusal> record() const;

 private:
  CudaDecodeStream(std::shared_ptr<CudaDriver> driver, AVBufferRef& device, std::uintptr_t context,
                   std::uintptr_t stream);

  std::shared_ptr<CudaDriver> driver_;
  BufferPtr device_;
  std::uintptr_t context_;
  std::uintptr_t stream_;
  std::shared_ptr<CudaDriver::EventPool> events_;  // declared after device_: released before it
};

struct HwDevice {
  HwApi api = HwApi::Software;
  const AVCodec* codec = nullptr;            // decoder that carries the hardware configuration
  AVPixelFormat format = AV_PIX_FMT_NONE;    // hardware format expected in get_format
  BufferPtr device;                          // AVHWDeviceContext
  std::unique_ptr<CudaDecodeStream> stream;  // Cuda only
  bool shared = false;                       // device of DecoderOptions::devices: its images stay on the GPU
};

// Decoder and device of this API for this codec, or a named refusal: codec without this API, codec outside
// Vulkan Video without DecoderOptions::vulkan_compute, library or device missing, UUID different from the
// render device's.
std::expected<HwDevice, Refusal> open_hw_device(AVCodecID codec, HwApi api, const DecoderOptions& options);

// FFmpeg's NVDEC decoder of this codec, or null: none is compiled in, or NVDEC does not decode the codec. Its
// name does not follow the codec's (mpeg2_cuvid decodes mpeg2video).
const AVCodec* cuvid_decoder(AVCodecID codec);

#if defined(KIRARI_HAVE_VA)
// VA-API on the first render node (/dev/dri/renderD*) whose driver decodes this codec; prefer_igpu puts the
// Intel iGPU first (it decodes AV1 and leaves the dedicated GPU to rendering).
std::expected<BufferPtr, Refusal> open_vaapi_device(AVCodecID codec, bool prefer_igpu);
#endif

// Codec decoded by the GPU's video queue (VK_KHR_video_decode_*); FFmpeg's other Vulkan hwaccels are compute
// shaders.
bool is_vulkan_video_codec(AVCodecID codec);

// UUID of a Vulkan device (VkPhysicalDeviceIDProperties::deviceUUID).
std::optional<DeviceUuid> vulkan_device_uuid(const AVBufferRef& device);

// Named refusal if no queue of the Vulkan device decodes this Vulkan Video codec; nothing to check for a
// codec decoded by compute shaders. FFmpeg only sees the absence at the first get_format, and
// ff_vk_decode_init then returns 0 ("Decoding of hevc is not supported by this device"): no image would come
// out, without falling back to the next attempt.
std::expected<void, Refusal> vulkan_decode_queue(const AVBufferRef& device, AVCodecID codec);

}  // namespace kirari::media
