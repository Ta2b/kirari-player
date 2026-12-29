// The interface fonts. The main one is embedded in the player (Inter, third_party/inter): the menu, the bar
// and the FPS counter look the same on Linux, Windows and macOS, whatever the desktop font (Noto Sans on
// Fedora, wider than Segoe UI). System fonts only serve the glyphs Inter lacks: Japanese, Chinese, Korean,
// symbols. A family chosen in the menu goes in front of Inter, which completes it.
#pragma once

#include <array>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/player/mapped_file.h"
#include "app/play/system/font_families.h"

struct ImFont;
struct ImFontAtlas;

namespace kirari::app::play {

// Inter 4.1, Regular (third_party/inter, SIL OFL 1.1), byte for byte.
extern const std::string_view kUiFontTtf;
// Its family name, for libass (osd_text.cpp).
inline constexpr std::string_view kUiFontFamily = "Inter";
// Pixels at scale 1, multiplied by the screen scale. Inter has a larger x-height than Segoe UI (0.546 em
// against 0.500): 16 px of Inter are the size of 17 px of Segoe UI.
inline constexpr float kUiFontSize = 16.0F;

// A system font, read into memory: its file and its number in a collection (.ttc).
struct FontFile {
  std::string path;
  int index = 0;
  std::shared_ptr<const MappedFile> data;  // mapped
};

// The system fallback fonts, in merge order (fontconfig outside Windows, the table below on Windows). Slow
// when cold: called on a thread (FontSearch, ui.h).
std::vector<FontFile> search_fonts();

// The embedded font, then fallbacks merged behind it; bold: the same, emboldened by FreeType (tooltip titles,
// panel_tip.cpp), nullptr without FreeType. chosen: the family of the settings, in front of the embedded
// font; null: none. False when it does not read, the interface then keeps the embedded one. The atlas must be
// empty; chosen and fallbacks must live as long as it.
bool load_fonts(ImFontAtlas& atlas, std::vector<FontFile>& fallbacks, ImFont*& bold,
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
