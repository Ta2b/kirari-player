// ASS script colors as VSFilter showed them. VSFilter drew on the YCbCr image by converting the script's
// colors through BT.601: on a BT.709 video, the player reads them back through BT.709, and typesetting was
// tuned by eye on that result. Reference behavior, rewritten and not taken: the-database-mpv sub/sd_ass.c
// mangle_colors, in "basic" mode (sub-ass-vsfilter-color-compat=basic, mpv's default). Basic mode only
// corrects this case: a TV.601 script, or one without a "YCbCr Matrix" header, on a limited-range BT.709
// video.
#pragma once

#include <cstdint>
#include <optional>

#include "core/frame.h"
#include "subs/subtitle_frame.h"

namespace kirari::subs {

// The script's "YCbCr Matrix" header, as libass reads it.
enum class ScriptMatrix : std::uint8_t {
  Absent,   // no header: VSFilter assumed TV.601
  None,     // "None": colors as is (converted text tracks)
  Bt601Tv,  // "TV.601"
  Other,    // TV.709, PC.601, unreadable…: nothing to correct in basic mode
};

// Matrix and range of the source video, on which the subtitles are laid.
struct VideoMatrix {
  ColorMatrix matrix = ColorMatrix::Bt709;
  ColorRange range = ColorRange::Limited;
  friend bool operator==(const VideoMatrix&, const VideoMatrix&) = default;
};

// true: this script, on this video, was shown by VSFilter with converted colors. An unknown video (nullopt)
// leaves the script's colors.
bool vsfilter_converts(ScriptMatrix script, const std::optional<VideoMatrix>& video);

// 8-bit RGB to 8-bit limited BT.601 YCbCr, read back to RGB through limited BT.709, each step rounded to
// nearest and clamped to [0, 255]. Alpha does not change.
Rgba8 vsfilter_bt601_on_bt709(Rgba8 color);

}  // namespace kirari::subs
