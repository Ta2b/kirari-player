// The themes' icons (theme_icons.h).
#include "app/play/ui/theme_icons.h"

#include <cmath>
#include <string>

#include <imgui.h>
#include <imgui_internal.h>

namespace kirari::app::play {
namespace {

ImWchar code_of(Icon icon) {
  constexpr unsigned kFirst = 0xE000;  // the private use area
  return static_cast<ImWchar>(kFirst + static_cast<unsigned>(icon));
}

// Only the interface thread reads and writes it, with ImGui's atlas.
ImFont*& font_in_use() {
  static ImFont* font = nullptr;
  return font;
}

}  // namespace

std::string icon_text(Icon icon) {
  // Three bytes: every code point of the private use area.
  const auto code = static_cast<unsigned>(code_of(icon));
  return {static_cast<char>(0xE0U | (code >> 12U)), static_cast<char>(0x80U | ((code >> 6U) & 0x3FU)),
          static_cast<char>(0x80U | (code & 0x3FU))};
}

namespace theme {

void set_icon_font(ImFont* font) {
  font_in_use() = font;
}
ImFont* icon_font() {
  return font_in_use();
}
bool has_icon(Icon icon) {
  return font_in_use() != nullptr && font_in_use()->IsGlyphInFont(code_of(icon));
}

}  // namespace theme

void draw_icon(ImDrawList* list, Icon icon, ImVec2 centre, float size, ImU32 color, float grown) {
  if (!theme::has_icon(icon) || (color & IM_COL32_A_MASK) == 0) return;
  // Whole pixels: a glyph is rasterized for one size and one place, a fraction would blur it.
  size = std::round(size);
  const ImVec2 at{std::round(centre.x - size * 0.5F), std::round(centre.y - size * 0.5F)};
  const int first = list->VtxBuffer.Size;
  list->AddText(theme::icon_font(), size, at, color, icon_text(icon).c_str());
  if (grown == 1.0F) return;
  const ImVec2 middle{at.x + size * 0.5F, at.y + size * 0.5F};
  for (int v = first; v < list->VtxBuffer.Size; ++v) {
    ImVec2& pos = list->VtxBuffer[v].pos;
    pos = {middle.x + (pos.x - middle.x) * grown, middle.y + (pos.y - middle.y) * grown};
  }
}

}  // namespace kirari::app::play
