// AVFrame to kirari::DecodedFrame: FrameData holds an AVFrame reference, and the last released copy returns
// the buffer to its pool. Internal to the module.
#pragma once

#include <cstdint>
#include <expected>
#include <memory>

#include "core/frame.h"
#include "core/types.h"
#include "media/av_util.h"

namespace kirari::media {

// GPU event to wait for before reading the image (the decode stream's CUevent), with what keeps it alive.
// handle 0: nothing to wait for. A Vulkan image carries its own timeline semaphore: to_decoded_frame reads it
// in the AVVkFrame.
struct ReadyEvent {
  std::uintptr_t handle = 0;
  std::uint64_t value = 0;  // Vulkan: timeline semaphore value; 0 for a CUevent
  std::shared_ptr<const void> owner;
};

// Decoded image, without identity or epoch: the source thread sets them. pts_us and duration_us come from the
// decoder, which fills the gaps; kNoPts if unknown. Refused: device or format outside core/frame.h, flipped
// image, Vulkan image with several VkImages (one wait per image, outside FrameData's contract).
// full_host_formats (DecoderOptions): a 4:4:4 host image comes out as Yuv444p16 and a 4:2:0 over 10 bits as
// P016, instead of 8- or 10-bit 4:2:0; with host_422 too, a 4:2:2 comes out as Yuv422p16. fallback_color: the
// stream's last valid color. A color tag only this image carries outside the vocabulary (per-sequence VUI the
// container did not state) takes it instead of refusing the image and stopping playback;
// `color_fallback_used` then says it was used.
std::expected<DecodedFrame, Refusal> to_decoded_frame(FramePtr frame, std::int64_t pts_us,
                                                      std::int64_t duration_us, ReadyEvent ready = {},
                                                      bool full_host_formats = false, bool host_422 = false,
                                                      const ColorInfo* fallback_color = nullptr,
                                                      bool* color_fallback_used = nullptr);

// Whether a GPU image in `memory` whose pool holds `sw_format` reaches the chain as it is. CUDA ingestion
// reads the interleaved 4:2:0 formats (NV12, P010, P016, and P012 read as P016); Vulkan ingestion also reads
// planar 4:2:0 and Yuv444p16 (compute decoders). Anything else (4:2:2, 4:4:4 under 16 bits, a format unknown
// to map_pixel_format) has no GPU conversion: the decoder goes to software, where it is converted. Other
// memories are copied to host memory first: true.
bool device_format_readable(FrameMemory memory, AVPixelFormat sw_format);
// The same for a decoded image, false for an image of an unknown device; true in host memory.
bool device_frame_readable(const AVFrame& frame);

// AVFrame held by an image of this module, nullptr for another FrameData. Tests only: the playback path
// sticks to FrameData.
const AVFrame* av_frame_of(const FrameData& data);

}  // namespace kirari::media
