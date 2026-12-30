// The pieces of the strips around the settings (strip_parts.h).
#include "app/play/ui/menu/strip_parts.h"

#include <algorithm>

#include <imgui_internal.h>

#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/window_tip.h"

namespace kirari::app::play::panel {

bool icon_button(const char* id, Icon icon, ImVec2 centre, float side, const char* text, ImU32 rest) {
  const ImRect box{{centre.x - side * 0.5F, centre.y - side * 0.5F},
                   {centre.x + side * 0.5F, centre.y + side * 0.5F}};
  ImGui::SetCursorScreenPos(box.Min);
  const bool pressed = ImGui::InvisibleButton(id, box.GetSize());
  const bool hovered = ImGui::IsItemHovered();
  // A button with a background is a disc; the others take the corners of the theme's fields.
  const float round =
      rest != 0 ? side * 0.5F : std::min(theme::look().frame_round * theme::unit(), side * 0.5F);
  ImDrawList* list = ImGui::GetWindowDrawList();
  if (rest != 0) list->AddRectFilled(box.Min, box.Max, rest, round);
  if (hovered) list->AddRectFilled(box.Min, box.Max, ImGui::GetColorU32(theme::colors().item_hover), round);
  draw_icon(list, icon, box.GetCenter(), std::min(18.0F * theme::unit(), side * 0.72F),
            ImGui::GetColorU32(hovered ? theme::colors().on_item_hover : theme::colors().text));
  if (text != nullptr && *text != '\0' && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal))
    draw_tip_beside(text);
  return pressed;
}

TitleFont::TitleFont(float size, bool strong) {
  ImFont* bold = strong ? state().bold : nullptr;
  ImGui::PushFont(bold != nullptr ? bold : ImGui::GetFont(), ImGui::GetStyle().FontSizeBase * size);
}

void drag_strip(const char* id, ImVec2 min, ImVec2 max) {
  ImGui::SetCursorScreenPos(min);
  ImGui::SetNextItemAllowOverlap();
  ImGui::InvisibleButton(id, {std::max(max.x - min.x, 1.0F), std::max(max.y - min.y, 1.0F)});
  if (ImGui::IsItemActivated()) ImGui::StartMouseMovingWindow(ImGui::GetCurrentWindow()->RootWindow);
}

}  // namespace kirari::app::play::panel
