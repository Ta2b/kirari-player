// Decoded frame and color description: what media hands to gpu. Part of core_types: no dependency outside the
// standard library.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <optional>
#include <span>

#include "core/film_grain.h"
#include "core/types.h"

namespace kirari {

// --- Timestamp ---

// Unknown timestamp, wherever a pts fits in a std::int64_t (DecodedFrame, ring, packets). media translates
// FFmpeg's AV_NOPTS_VALUE into kNoPts; a module that prefers std::optional (core/cadence) goes through
// known_pts and pts_or_unknown, the only two conversions. A computation on a pts must first rule out kNoPts.
inline constexpr std::int64_t kNoPts = std::numeric_limits<std::int64_t>::min();

constexpr std::optional<std::int64_t> known_pts(std::int64_t pts_us) {
  if (pts_us == kNoPts) return std::nullopt;
  return pts_us;
}

constexpr std::int64_t pts_or_unknown(std::optional<std::int64_t> pts_us) {
  return pts_us.value_or(kNoPts);
}

// The longest gap between two sources that interpolation fills (chain/run/rife_plan.h): longer, it is a hole
// or a resume. What an interpolated frame takes from both of them, such as the flash limiter's gains
// (media/flash_dimmer.h), reads the same bound.
inline constexpr std::int64_t kMaxPairGapUs = 250'000;

// --- Format and color ---

enum class PixelFormat : std::uint8_t {
  Nv12,         // 8 bits, interleaved chroma
  P010,         // 10 bits in 16, interleaved chroma
  P016,         // 16 bits, interleaved chroma
  Yuv420p,      // 8-bit planar
  Yuv420p10,    // 10 bits in 16, planar
  Yuv444p16,    // proven fallback of the ring
  Yuv422p16,    // 16-bit planar 4:2:2, software decoding only (DecoderOptions::host_422)
  Rgba16Unorm,  // default ring format
  Rgba8Unorm,
};

enum class ColorMatrix : std::uint8_t { Bt601, Bt709, Bt2020Ncl, Rgb };
enum class ColorRange : std::uint8_t { Limited, Full };
enum class Transfer : std::uint8_t { Bt1886, Srgb, Linear, Pq, Hlg };
// DciP3: SMPTE 431 (DCI white); DisplayP3: SMPTE 432 (same primaries, D65 white).
enum class Primaries : std::uint8_t { Bt709, Bt601_625, Bt601_525, Bt2020, DciP3, DisplayP3 };
enum class ChromaSiting : std::uint8_t { Left, Center, TopLeft };

// HDR10 metadata: mastering display (SMPTE ST 2086) and light levels.
struct HdrMetadata {
  std::array<float, 6> primaries_xy{};  // R, G, B as (x, y)
  std::array<float, 2> white_xy{};
  float max_luminance = 0.0F;  // nits
  float min_luminance = 0.0F;  // nits
  float max_cll = 0.0F;        // nits, 0 if unknown
  float max_fall = 0.0F;       // nits, 0 if unknown
  bool operator==(const HdrMetadata&) const = default;
};

struct ColorInfo {
  ColorMatrix matrix = ColorMatrix::Bt709;
  ColorRange range = ColorRange::Limited;
  Transfer transfer = Transfer::Bt1886;
  Primaries primaries = Primaries::Bt709;
  ChromaSiting siting = ChromaSiting::Left;
  std::optional<HdrMetadata> hdr;
};

// --- Pixel memory ---

// Where the pixels of a frame live.
enum class FrameMemory : std::uint8_t { Host, Cuda, Vulkan, D3d11, VaApi, VideoToolbox };

// State of a Vulkan image between two submissions, as the AVVkFrame records it.
struct VulkanImageState {
  std::uint32_t layout = 0;                   // VkImageLayout; 0: VK_IMAGE_LAYOUT_UNDEFINED
  std::uint32_t queue_family = 0xFFFF'FFFFU;  // VK_QUEUE_FAMILY_IGNORED: shared image (CONCURRENT)
};

// What a submission that reads a Vulkan image must respect (hwcontext_vulkan.h): wait for wait_value, start
// from state with its first barrier, signal signal_value.
struct VulkanImageAccess {
  std::uintptr_t semaphore = 0;    // the image's timeline VkSemaphore
  std::uint64_t wait_value = 0;    // current value of the image
  std::uint64_t signal_value = 0;  // wait_value + 1
  VulkanImageState state;
  // How the image was created (AVVulkanFramesContext): its usages (VkImageUsageFlags), its flags
  // (VkImageCreateFlags) and its format (VkFormat). A reader reads its planes in place when it is sampleable
  // with a mutable format; 0: unknown, it copies it.
  std::uint32_t usage = 0;
  std::uint32_t flags = 0;
  std::uint32_t format = 0;
};

// Owner of the pixels. media implements it around an AVFrame reference; the last released copy of
// DecodedFrame returns the buffer to its pool.
class FrameData {
 public:
  virtual ~FrameData() = default;
  virtual FrameMemory memory() const = 0;
  virtual int plane_count() const = 0;
  // Host memory only: bytes and row pitch of plane i.
  virtual std::span<const std::byte> host_plane(int plane) const = 0;
  virtual std::size_t host_stride(int plane) const = 0;
  // GPU memory: native pointer of plane i (CUdeviceptr, VkImage, ID3D11Texture2D…).
  virtual std::uintptr_t native_plane(int plane) const = 0;
  // Linear GPU memory (Cuda): row pitch of plane i, in bytes. 0 for opaque memory, whose layout only the
  // driver knows (VkImage, D3D11 texture, unexported VA-API surface, CVPixelBuffer), and for the host, which
  // has host_stride.
  virtual std::size_t native_pitch(int plane) const = 0;
  // What to wait for on the GPU before reading, 0 if nothing: CUevent of the decode stream (Cuda), or
  // timeline VkSemaphore of the AVVkFrame (Vulkan).
  virtual std::uintptr_t ready_event() const = 0;
  // Vulkan: the value of ready_event's timeline semaphore that marks the end of decoding, read at delivery. 0
  // for a CUevent or without a wait. The player keeps the image until its own read has finished on the GPU:
  // FFmpeg may rewrite it as soon as it returns to the pool. This is only a snapshot: a Vulkan read goes
  // through begin_vulkan_access.
  virtual std::uint64_t ready_value() const = 0;

  // Vulkan: opens access to the image for one submission, under the AVVkFrame lock. The decoder may keep the
  // image as a reference and read it again while the player holds it: each submission therefore follows the
  // state recorded in the image (value, layout, queue), never the snapshot from delivery. Each call is
  // followed, on the same thread, by an end_vulkan_access right after vkQueueSubmit, without waiting for the
  // submitted work to finish. Refusal: image not in Vulkan memory (FormatUnsupported).
  virtual std::expected<VulkanImageAccess, Refusal> begin_vulkan_access() const {
    return std::unexpected(Refusal{RefusalCode::FormatUnsupported, "frame without Vulkan access"});
  }
  // Closes access and releases the lock. submitted: the submission signals signal_value, which becomes the
  // image's value, and leaves it in after. false: nothing was submitted, the image keeps its value and state,
  // otherwise the decoder would wait for a value never signaled.
  virtual void end_vulkan_access(const VulkanImageState& /*after*/, bool /*submitted*/) const {}

  // Native memory: the batch of images (decoder pool) this one comes from. Two images of the same batch
  // return the same number; an image handle only designates another object once its batch is destroyed.
  // native_pool keeps the batch alive as long as the returned pointer is: while it is held, no other batch
  // can take its number. 0 and null: host image.
  virtual std::uintptr_t native_pool_id() const { return 0; }
  virtual std::shared_ptr<const void> native_pool() const { return nullptr; }
};

// --- Decoded frame and delivery ---

// The decoding fallback works on even dimensions (4:2:0 chroma, Vulkan and CUDA kernels): an odd source loses
// its last column or row at ingestion. TrackInfo keeps its logical dimension; only the geometry of the
// processed pixels uses this conversion, whose crop the player reports.
constexpr int chain_dimension(int n) {
  return n - (n & 1);
}

struct DecodedFrame {
  SourceId id;  // explicit identity: the pool recycles addresses
  int width = 0;
  int height = 0;
  PixelFormat format = PixelFormat::Nv12;
  ColorInfo color;
  std::int64_t pts_us = kNoPts;  // presentation timestamp, microseconds; kNoPts if unknown
  std::int64_t duration_us = 0;  // nominal duration, microseconds
  // The film taken out of a telecine: the timestamp the file gives the picture, which pts_us evens out from
  // wherever decoding started. kNoPts: pts_us is the file's. See shot_us.
  std::int64_t file_us = kNoPts;
  std::uint32_t epoch = 0;  // incremented at each Flush; a frame from a past epoch is dropped
  std::shared_ptr<const FrameData> data;
  // The pixel shape (SAR) the stream gives this frame; 0/1 if it gives none.
  int sar_num = 0;
  int sar_den = 1;
  // Where the packet of this frame starts in the file, for a keyframe only; -1 otherwise or if unknown.
  std::int64_t file_pos = -1;
  // Damaged at decoding (AV_FRAME_FLAG_CORRUPT, decode_error_flags): shown, but neither reused nor an anchor
  // of SPAN reuse (chain/run/upscale_reuse.h).
  bool corrupt = false;
  // The AV1 grain the decoder did not apply (DecoderOptions::grain_split): nothing otherwise.
  std::shared_ptr<const Av1Grain> grain;
};

// The instant that dates the frame among the shots of the pre-analysis, a second decoding of the file: both
// give the same picture the same one, wherever each started.
constexpr std::int64_t shot_us(const DecodedFrame& frame) {
  return frame.file_us != kNoPts ? frame.file_us : frame.pts_us;
}

// What media calls to deliver a frame; gpu implements it through its inbox. false: the bound is reached, the
// producer waits for a Credit.
class FrameSink {
 public:
  virtual ~FrameSink() = default;
  virtual bool try_push(DecodedFrame&& frame) = 0;
};

}  // namespace kirari
