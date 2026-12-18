// The fonts the player ships for subtitles. An ASS file that names its font (attached or from the system)
// keeps it; text tracks (SRT, WebVTT) and an ASS whose font is missing take Gandhi Sans
// (third_party/gandhi-sans), the dialogue font of fansub anime subtitles. Japanese, Chinese and Korean come
// from the system's fonts; under Linux, the package ships Noto Sans CJK JP as a last resort (fonts/ next to
// the player) for a system that has none.
#pragma once

#include <filesystem>
#include <string_view>

#include "subs/subtitle_renderer.h"

namespace kirari::app::play {

// The four styles of Gandhi Sans, byte for byte (src/app/CMakeLists.txt).
extern const std::string_view kGandhiSansRegular;
extern const std::string_view kGandhiSansItalic;
extern const std::string_view kGandhiSansBold;
extern const std::string_view kGandhiSansBoldItalic;

inline constexpr std::string_view kSubtitleFamily = "Gandhi Sans";
// Gandhi Sans is a little narrower than Trebuchet MS: widened by 5 %, it keeps its line length.
inline constexpr double kSubtitleScaleX = 1.05;
// The subtitle font of Crunchyroll and ADN, proprietary: replaced by Gandhi Sans where it is missing.
inline constexpr std::string_view kCrunchyrollFamily = "Trebuchet MS";
// The name of the CJK fallback file in fonts/ next to the player (tools/release/fetch-fonts.sh).
inline constexpr std::string_view kBundledCjkFile = "NotoSansCJKjp-Regular.otf";

// fonts/<kBundledCjkFile> next to the player; empty if it is not there (Windows, macOS, local build).
std::filesystem::path bundled_cjk_font();

// options, with the shipped fonts: Gandhi Sans attached and taken by default, in place of Trebuchet MS when
// the system does not have it, the shipped CJK font as a last resort.
subs::RendererOptions with_subtitle_fonts(subs::RendererOptions options);

}  // namespace kirari::app::play
