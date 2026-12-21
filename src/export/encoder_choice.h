// The choice of an export's encoder: the FFmpeg encoders to try, in order, for a codec, a quality and the
// render GPU, with their options. Pure logic, without FFmpeg: video_encoder.cpp opens the first that accepts
// (an encoder absent from this FFmpeg build is skipped).
//
// The order follows the render GPU: NVENC on an NVIDIA card, Vulkan Video then AMF and VA-API on an AMD, QSV
// then VA-API on an Intel (Vulkan Video first when it encodes on the render device), VideoToolbox on a Mac;
// Media Foundation (Windows) and Vulkan Video come next, for any GPU. The qualities aim at a result visually
// identical to live playback: low constant quantization, 10 bits except in H.264.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace kirari::exporter {

enum class Codec : std::uint8_t {
  Hevc,      // HEVC Main 10: the default, read everywhere
  Av1,       // 10-bit AV1: more compact, recent hardware encoder (RTX 40, RDNA 3, Arc)
  H264,      // 8-bit H.264: compatibility
  Lossless,  // lossless 10-bit FFV1, encoded by the processor: very heavy files
};
inline constexpr int kCodecCount = 4;

enum class Quality : std::uint8_t { VeryHigh, High, Standard };
inline constexpr int kQualityCount = 3;

// Plane layout the encoder reads in host memory.
enum class Layout : std::uint8_t {
  P010,       // Y, then interleaved U and V; 10 bits in the high bits of 16
  Nv12,       // the same in 8 bits
  Yuv420p10,  // Y, U and V separate; 10 bits in the low bits of 16
};

// How the encoder receives its images.
enum class Upload : std::uint8_t {
  Host,    // images in host memory, copied by the encoder itself
  Cuda,    // CUDA memory: the renderer copies its planes there on the GPU, NVENC reads them without the host;
           // a host image is uploaded there (av_hwframe_transfer_data)
  Vaapi,   // VA-API surfaces, uploaded from the host (av_hwframe_transfer_data)
  Vulkan,  // Vulkan Video images, uploaded likewise
};

enum class GpuVendor : std::uint8_t { Nvidia, Amd, Intel, Apple, Other };
// The vendor of a PCI ID (VkPhysicalDeviceProperties::vendorID).
GpuVendor vendor_of(std::uint32_t pci_vendor);

struct EncoderOption {
  std::string key;  // option of the encoder or of AVCodecContext (av_opt_set)
  std::string value;
  bool operator==(const EncoderOption&) const = default;
};

// The option sets the rate control or the quality target (cq, crf, qp, global_quality, rc…): an encoder that
// refuses it would encode at its default bitrate, so the attempt fails instead of ignoring it.
bool sets_quality(std::string_view key);

struct EncoderCandidate {
  std::string name;   // "hevc_nvenc"
  std::string label;  // "NVENC", for the interface and the log
  Upload upload = Upload::Host;
  bool ten_bit = true;  // P010 (or 10-bit YUV 4:2:0); false: NV12
  std::vector<EncoderOption> options;
  // The options of a recent generation (Ada, Blackwell), each a set added to options and tried before it, the
  // most demanding first: an older GPU refuses them at opening.
  std::vector<std::vector<EncoderOption>> recent;
  // The reduced set, tried when the GPU refuses an option of the first (B-frames, temporal AQ of an older
  // generation): rate control and quantization only.
  std::vector<EncoderOption> fallback;
};

// The encoders to try, best first. Always at least one. render_device: the render Vulkan device is given to
// the encoder (EncoderSetup::vulkan_device), Vulkan Video can read its images there without a host readback;
// on an Intel, it then goes before Quick Sync.
std::vector<EncoderCandidate> encoder_candidates(Codec codec, Quality quality, GpuVendor vendor,
                                                 bool render_device = false);

std::string_view label(Codec codec);      // "HEVC 10-bit"
std::string_view label(Quality quality);  // "Very high"

}  // namespace kirari::exporter
