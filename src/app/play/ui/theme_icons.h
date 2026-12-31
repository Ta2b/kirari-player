// The themes' icons: each one but Classic, whose icons are drawn as lines (controls_icons.h), has a small
// font with the icons of its design system (third_party/theme-icons, made by tools/ui/theme_icons.py). A
// glyph fills the square of its size, so that every icon keeps the margins its designer gave it.
#pragma once

#include <cstdint>
#include <string>

#include <imgui.h>

namespace kirari::app::play {

// In the order of NAMES (tools/ui/theme_icons.py): the code points follow from it.
enum class Icon : std::uint8_t {
  Play,
  Pause,
  Previous,
  Next,
  Back,
  Forward,
  Speaker,
  Mute,
  Subtitles,
  Audio,
  Fullscreen,
  LeaveFullscreen,
  Gear,
  Close,
  Right,
  Left,
  Down,
  Up,
  UpDown,
  Check,
  Warning,
  Folder,
  Undo,
  Redo,
  Preset,
  Upscale,
  Motion,
  Image,
  Apps,
  Screen,
  Globe,
  Export,
  Translate,
  Enhance,
  Stabilize,
  Hdr,
  Palette,
  Moon,
  List,
  Menu,
};

// The icon's character, for a text.
std::string icon_text(Icon icon);

namespace theme {

// The theme's icon font in the atlas, given when the fonts load; null in Classic.
void set_icon_font(ImFont* font);
ImFont* icon_font();
// The theme has this icon.
bool has_icon(Icon icon);

}  // namespace theme

// The icon centred on `centre`, in a square of `size` pixels. grown, around 1: the size of a hover or of a
// press. Nothing if the theme does not have it.
void draw_icon(ImDrawList* list, Icon icon, ImVec2 centre, float size, ImU32 color, float grown = 1.0F);

// The growth nearest to `share` that adds whole pixels on each side of an icon of `size` pixels: one that
// stays, under the pointer, is then as sharp as at rest.
float whole_growth(float size, float share);

}  // namespace kirari::app::play
