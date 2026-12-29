// The theme's panes behind windows and menus (glass_windows.h).
#include "app/play/ui/glass_windows.h"

#include <algorithm>

#include <imgui_internal.h>

namespace kirari::app::play {
namespace {

// The opacity the window was drawn with, fades included: that of its most opaque point.
float opacity_of(const ImDrawList& list) {
  ImU32 most = 0;
  for (const ImDrawVert& vertex : list.VtxBuffer)
    most = std::max(most, (vertex.col & IM_COL32_A_MASK) >> IM_COL32_A_SHIFT);
  return static_cast<float>(most) / 255.0F;
}

bool carries_glass(ImDrawList& list) {
  return std::ranges::any_of(list.CmdBuffer,
                             [&](ImDrawCmd& command) { return glass_of(list, command) != nullptr; });
}

void draw_edge(ImDrawList* list, ImVec4 color, ImVec2 min, ImVec2 max, float round, float opacity) {
  if (color.w <= 0.0F) return;
  color.w *= opacity;
  const float thick = std::max(1.0F, theme::unit());
  const float half = thick * 0.5F;
  list->AddRect({min.x + half, min.y + half}, {max.x - half, max.y - half},
                ImGui::ColorConvertFloat4ToU32(color), std::max(round - half, 0.0F), ImDrawFlags_None, thick);
}

}  // namespace

GlassShape pane_shape(const theme::Pane& pane, ImVec2 min, ImVec2 max, float round, float opacity) {
  const float s = theme::unit();
  return {.min = min,
          .max = max,
          .round = round,
          .unit = s,
          .blur = pane.spread * s,
          .lens = pane.lens * s,
          .shadow = pane.shadow * s,
          .tint = pane.tint,
          .saturation = pane.saturation,
          .brightest = pane.brightest,
          .rim = pane.rim,
          .grain = pane.grain,
          .opacity = opacity,
          .plain = pane.plain};
}

void draw_pane(ImDrawList* list, const theme::Pane& pane, ImVec2 min, ImVec2 max, float round,
               float opacity) {
  add_glass(list, pane_shape(pane, min, max, round, opacity));
  draw_edge(list, pane.edge, min, max, round, opacity);
}

void back_window(float opacity) {
  const theme::Pane& pane = theme::look().panel;
  if (!pane.on()) return;
  const ImGuiWindow* window = ImGui::GetCurrentWindow();
  const ImVec2 max{window->Pos.x + window->Size.x, window->Pos.y + window->Size.y};
  add_glass_behind(window->DrawList, pane_shape(pane, window->Pos, max, window->WindowRounding, opacity));
  ImDrawList* list = window->DrawList;
  list->PushClipRectFullScreen();
  draw_edge(list, pane.edge, window->Pos, max, window->WindowRounding, opacity);
  list->PopClipRect();
}

void back_windows() {
  const theme::Look& look = theme::look();
  for (ImGuiWindow* window : GImGui->Windows) {
    if (!window->Active || window->Hidden || (window->Flags & ImGuiWindowFlags_NoBackground) != 0) continue;
    const bool menu = (window->Flags & (ImGuiWindowFlags_Popup | ImGuiWindowFlags_Tooltip)) != 0;
    if (!menu && window->RootWindow != window) continue;
    const theme::Pane& pane = menu ? look.menus : look.panel;
    if (!pane.on() || carries_glass(*window->DrawList)) continue;
    const ImVec2 max{window->Pos.x + window->Size.x, window->Pos.y + window->Size.y};
    add_glass_behind(window->DrawList, pane_shape(pane, window->Pos, max, window->WindowRounding,
                                                  opacity_of(*window->DrawList)));
  }
}

}  // namespace kirari::app::play
