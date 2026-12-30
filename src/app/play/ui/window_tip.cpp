// The short tooltips (window_tip.h).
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

void place_tip_beside(ImVec2 text) {
  const ImVec2 min = ImGui::GetItemRectMin();
  const ImVec2 max = ImGui::GetItemRectMax();
  const float width = ImGui::GetIO().DisplaySize.x;
  const float middle = (min.x + max.x) * 0.5F;
  const float tip = text.x + 2.0F * ImGui::GetStyle().WindowPadding.x;
  const float tall = text.y + 2.0F * ImGui::GetStyle().WindowPadding.y;
  float left = middle - tip * 0.5F;
  if (middle > width * 0.8F)
    left = max.x - tip;
  else if (middle < width * 0.2F)
    left = min.x;
  left = std::clamp(left, tip_margin(), std::max(tip_margin(), width - tip_margin() - tip));
  const float gap = ImGui::GetFontSize() * 0.25F;
  const bool above = min.y > ImGui::GetIO().DisplaySize.y * 0.25F;
  ImGui::SetNextWindowPos({left, above ? std::max(min.y - gap - tall, 0.0F) : max.y + gap});
}

void draw_tip_beside(std::string_view text) {
  place_tip_beside(ImGui::CalcTextSize(text.data(), text.data() + text.size(), false, tip_room()));
  draw_tip(text);
}

}  // namespace kirari::app::play
