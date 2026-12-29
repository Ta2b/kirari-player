// The interface fonts. Those of the themes are embedded in the player (third_party/inter, theme-fonts): the
// menu, the bar and the FPS counter look the same on Linux, Windows and macOS, whatever the desktop font.
// System fonts only serve the glyphs they lack: Japanese, Chinese, Korean, symbols. A family chosen in the
// menu goes in front of the theme's, which completes it.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/player/mapped_file.h"
#include "app/play/system/font_families.h"

struct ImFont;
struct ImFontAtlas;

namespace kirari::app::play {

enum class UiTheme : std::uint8_t;  // settings.h

// Inter 4.1, Regular (third_party/inter, SIL OFL 1.1), byte for byte.
extern const std::string_view kUiFontTtf;
// Its family name, for libass (osd_text.cpp).
inline constexpr std::string_view kUiFontFamily = "Inter";
// Pixels at scale 1, multiplied by the screen scale. Inter has a larger x-height than Segoe UI (0.546 em
// against 0.500): 16 px of Inter are the size of 17 px of Segoe UI.
inline constexpr float kUiFontSize = 16.0F;

// The font of a theme (theme.h), and its icons.
struct ThemeFont {
  std::string_view family;  // its name, for the menu
  std::string_view ttf;
  unsigned regular = 0;  // the named instance of a variable font for the text; 0: the file as it is
  std::string_view strong_ttf = {};  // the titles' file; empty: the text's
  unsigned strong = 0;               // and its instance; 0: the text's, emboldened by FreeType
  // ImGui counts a font's ascent and descent: the same letters need another size from one font to the next.
  float size = kUiFontSize;
  std::string_view icons;  // theme_icons.h; empty: Classic draws its own
  std::string_view system =
      {};  // the system's font this theme takes before the embedded one, where it exists
};
ThemeFont theme_font(UiTheme theme);

// A system font, read into memory: its file and its number in a collection (.ttc).
struct FontFile {
  std::string path;
  int index = 0;
  std::shared_ptr<const MappedFile> data;  // mapped
};

// The system fallback fonts, in merge order (fontconfig outside Windows, the table below on Windows). Slow
// when cold: called on a thread (FontSearch, ui.h).
std::vector<FontFile> search_fonts();

// The fonts of the atlas: the text's, the titles' (null without FreeType, which reads a variable font's
// weight and emboldens the others) and the theme's icons (null in Classic).
struct LoadedFonts {
  ImFont* bold = nullptr;
  ImFont* icons = nullptr;
  bool chosen = false;  // the family of the settings was read
};

// The theme's font, then fallbacks merged behind it. chosen: the family of the settings, in front of the
// theme's; null: none. When it does not read, the interface keeps the theme's. The atlas must be empty;
// chosen and fallbacks must live as long as it.
LoadedFonts load_fonts(ImFontAtlas& atlas, std::vector<FontFile>& fallbacks, const ThemeFont& theme,
                       const FamilyFile* chosen = nullptr);

struct WindowsFontGroup {
  std::string_view role;                  // for the log
  bool required = false;                  // without it, no fallback font
  std::array<const wchar_t*, 4> files{};  // the first one that reads is used; nullptr: end of list
};

// On Windows, where there is no fontconfig, the fallback fonts that Windows 10 and 11 always install, by
// group, in the order ImGui merges them (a glyph comes from the first group that has it):
// - Segoe UI (accented Latin, Greek, Cyrillic), for whatever Inter lacks;
// - Yu Gothic for Japanese track titles (Meiryo or MS Gothic failing that), before Chinese: common ideograms
//   keep their Japanese shape;
// - Malgun Gothic for Korean and Microsoft YaHei for Chinese, without which a "한국어" track or a Chinese
// title
//   would show as boxes;
// - Segoe UI Symbol for symbols (▶, rules).
// Outside Windows the table only serves the test.
inline constexpr std::array<WindowsFontGroup, 5> kWindowsFonts{{
    {.role = "latin", .required = true, .files = {L"segoeui.ttf", L"arial.ttf"}},
    {.role = "Japanese", .files = {L"YuGothM.ttc", L"YuGothR.ttc", L"meiryo.ttc", L"msgothic.ttc"}},
    {.role = "Korean", .files = {L"malgun.ttf", L"gulim.ttc"}},  // i18n-ok: log
    {.role = "Chinese", .files = {L"msyh.ttc", L"msyh.ttf", L"simsun.ttc"}},
    {.role = "symboles", .files = {L"seguisym.ttf"}},
}};

}  // namespace kirari::app::play
