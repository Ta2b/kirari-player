// Translation of FFmpeg's descriptions (pixel format, color, HDR10) into core/frame.h's vocabulary. Internal
// to the module. A value this vocabulary cannot express is refused, never silently approximated.
#pragma once

#include <expected>
#include <optional>

extern "C" {
#include <libavutil/frame.h>
#include <libavutil/pixfmt.h>
}

#include "core/frame.h"
#include "core/types.h"

namespace kirari::media {

std::expected<PixelFormat, Refusal> map_pixel_format(AVPixelFormat format);

// Color of a decoded image, sw_format being the pixel format (the pool's for a hardware image). Unset fields
// are guessed as mpv does; the HDR10 metadata comes from the image's side data, and only for a PQ or HLG
// transfer: in SDR, it is ignored.
std::expected<ColorInfo, Refusal> color_info(const AVFrame& frame, AVPixelFormat sw_format);

// Mastering display (SMPTE ST 2086) and light levels; std::nullopt if the image carries none that can be
// read. A field outside physical bounds stays unknown, and says nothing of the others.
std::optional<HdrMetadata> hdr_metadata(const AVFrame& frame);

}  // namespace kirari::media
