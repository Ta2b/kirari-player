// The tooltips outside the menu (window_tip.h).
#include "app/play/ui/window_tip.h"

#include <algorithm>

#include <imgui.h>

namespace kirari::app::play {

float tip_margin() {
  return ImGui::GetFontSize() * 0.5F;
}

float tip_room() {
  const float sides = 2.0F * (tip_margin() + ImGui::GetStyle().WindowPadding.x);
  return std::max(ImGui::GetIO().DisplaySize.x - sides, ImGui::GetFontSize());
}

void draw_tip(std::string_view text) {
  if (!ImGui::BeginTooltip()) return;
  ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + tip_room());
  ImGui::TextUnformatted(text.data(), text.data() + text.size());
  ImGui::PopTextWrapPos();
  ImGui::EndTooltip();
}

}  // namespace kirari::app::play
