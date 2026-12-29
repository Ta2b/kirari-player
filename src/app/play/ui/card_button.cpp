// The cards' button (card_button.h).
#include "app/play/ui/card_button.h"

#include <algorithm>
#include <cstddef>

#include <imgui.h>

#include "app/play/ui/hover_ink.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play {

bool card_button(const char* label, float width, bool primary) {
  const ImVec4 fill = primary ? ImVec4(0.95F, 0.95F, 0.96F, 1.0F) : theme::colors().raised;
  const ImVec4 hover = inked(primary ? ImVec4(1.0F, 1.0F, 1.0F, 1.0F) : theme::colors().raised_hover);
  ImGui::PushStyleColor(ImGuiCol_Button, fill);
  ImGui::PushStyleColor(ImGuiCol_ButtonHovered, hover);
  ImGui::PushStyleColor(ImGuiCol_ButtonActive, hover);
  ImGui::PushStyleColor(ImGuiCol_Text, primary ? ImVec4(0.05F, 0.06F, 0.08F, 1.0F) : ImVec4(1, 1, 1, 0.95F));
  const bool pressed = ImGui::Button(label, {width, 0.0F});
  ImGui::PopStyleColor(4);
  return pressed;
}

float card_button_width(const char* label) {
  return ImGui::CalcTextSize(label).x + 2.0F * ImGui::GetStyle().FramePadding.x;
}

std::vector<CardSlot> card_row(std::span<const float> needs, float inner, float spacing) {
  std::vector<CardSlot> out(needs.size());
  for (std::size_t from = 0; from < needs.size();) {
    // As many buttons as this line holds, one at least.
    float taken = needs[from];
    std::size_t to = from + 1;
    for (; to < needs.size() && taken + spacing + needs[to] <= inner; ++to) taken += spacing + needs[to];
    const auto count = static_cast<float>(to - from);
    const float equal = (inner - spacing * (count - 1.0F)) / count;
    const bool same = std::ranges::max(needs.subspan(from, to - from)) <= equal;
    const float share = std::max(inner - taken, 0.0F) / count;
    for (std::size_t i = from; i < to; ++i)
      out[i] = {.width = same ? equal : std::min(needs[i] + share, inner), .new_line = i == from && from > 0};
    from = to;
  }
  return out;
}

}  // namespace kirari::app::play
