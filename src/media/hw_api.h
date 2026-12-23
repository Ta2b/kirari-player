// Hardware decoding API and video decoder options.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "core/gpu_device.h"
#include "core/types.h"

struct AVBufferRef;

namespace kirari::media {

enum class HwApi : std::uint8_t { Cuda, Vulkan, D3d11va, Vaapi, VideoToolbox, Software };

std::string_view name(HwApi api);

// UUID of the render device (pl_gpu.uuid): the single type of core/gpu_device.h.
using DeviceUuid = kirari::DeviceUuid;

// Device context already created by another module, for example libplacebo's VkDevice wrapped in an
// AVHWDeviceContext: the decoder shares it instead of creating one. Called at opening, from the thread that
// opens the decoder.
class HwDeviceSource {
 public:
  virtual ~HwDeviceSource() = default;
  // New reference on this API's AVHWDeviceContext, or nullptr.
  virtual AVBufferRef* device(HwApi api) const = 0;
};

struct DecoderOptions {
  // Order of attempts; without Software, no software fallback is allowed.
  std::vector<HwApi> attempts;
  std::optional<DeviceUuid> render_device;  // required by Cuda and, if known, checked by Vulkan
  // Windows: LUID of the render adapter, so that D3D11VA decodes on the same GPU (a hybrid laptop has a
  // default adapter that can be the iGPU).
  std::optional<DeviceLuid> render_luid;
  const HwDeviceSource* devices = nullptr;
  int extra_hw_frames = 4;  // extra surfaces for gpu's lookahead, [0, 32]
  // Software decoding, [0, 64]. 0: automatic, one thread per core and kAutoDecoderThreads at most. Each frame
  // thread delays the first image of a video packet, and so by a few audio packets read before it.
  int threads = 0;
  // By default Vulkan only decodes the Vulkan Video codecs (H.264, HEVC, AV1, VP9), on the GPU's video queue.
  // FFmpeg's compute-shader Vulkan decoders (ffv1, prores, prores_raw, dpx, apv) are only tried if this is
  // true: they take the compute that gpu reserves for upscaling and interpolation, and their failure only
  // shows at the first keyframe, after opening. The player never sets it: tests only.
  bool vulkan_compute = false;
  // Each hardware image copied into host memory (av_hwframe_transfer_data): the hardware decoder offloads the
  // CPU even for a backend that does not import its surfaces (Vulkan with VA-API). A few MB per image on the
  // bus, against software decoding of a 10-bit HEVC. Except for the images of a shared device (devices),
  // which its owner reads in place.
  bool download = false;
  // The chain reads 16-bit 4:4:4 (Yuv444p16) and 16-bit 4:2:0 (P016) in host memory: a 4:4:4 software source
  // keeps its whole chroma until upscaling and a 12-bit source its 12 bits, instead of 10-bit 4:2:0. False:
  // everything comes down to 8- or 10-bit 4:2:0.
  bool full_host_formats = false;
  // With full_host_formats: the chain also reads 16-bit 4:2:2 (Yuv422p16), which then keeps its whole chroma
  // in height instead of being reduced to 4:2:0.
  bool host_422 = false;
  // Decoded images the downstream holds at once (SourceLoop, the gpu stage, the backend), [0, 32]. Non-zero
  // under NVDEC: surfaces come out without a safety copy (AV_HWACCEL_FLAG_UNSAFE_OUTPUT) and extra_hw_frames
  // rises to at least this number. A held image then keeps a decoder output surface, reserved in advance
  // (nvdec.c:417: as many as the pool, 64 at most), instead of a copy in the CUDA pool; one more would not
  // map, and the image would be lost. The price: about 25 more surfaces than with the copy, ~80 MB at 1080p 8
  // bits; beyond kMaxDirectSurfacePixels, the copy stays.
  int direct_surfaces = 0;
  // Software decoding through FFmpeg's NVDEC decoder (cuvid_decoder), which returns the image reduced to this
  // size ("256x144", its resize option) in host memory: the shot pre-analysis only needs a few points. Empty,
  // or cuvid decoder missing or refused (no NVIDIA GPU): the ordinary software decoder, the logged fallback.
  // So does a track in fields (TrackInfo::in_fields): reduced, its lines mix the two, and FFmpeg's decoder
  // drops the repeated fields.
  std::string cuvid_resize;
  // AV1 grain is not applied at decoding but exported (DecodedFrame::grain), so that the chain works on the
  // clean image; the screen resynthesizes it at the Grain setting (docs/av1-grain.md). The player always sets
  // it; the export sets it when libplacebo renders (no sink), which resynthesizes it too. No effect outside
  // AV1.
  bool grain_split = false;
};

inline constexpr int kMaxExtraHwFrames = 32;
// Beyond 2560 × 1440, the direct surfaces would cost more than 300 MB (10 bits): the safety copy, one per
// image, costs less than them on a 6 GB card.
inline constexpr std::int64_t kMaxDirectSurfacePixels = std::int64_t{2560} * 1440;
inline constexpr int kMaxDecoderThreads = 64;
inline constexpr int kAutoDecoderThreads = 8;

// A discarded attempt and why.
struct Attempt {
  HwApi api = HwApi::Software;
  Refusal why{};
};

}  // namespace kirari::media
