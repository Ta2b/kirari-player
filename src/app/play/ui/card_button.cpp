// Le bouton des cartes (card_button.h).
#include "app/play/ui/card_button.h"

#include <imgui.h>

#include "app/play/ui/hover_ink.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play {

bool card_button(const char* label, float width, bool primary) {
  const ImVec4 fill = primary ? ImVec4(0.95F, 0.95F, 0.96F, 1.0F) : theme::kRaised;
  const ImVec4 hover = inked(primary ? ImVec4(1.0F, 1.0F, 1.0F, 1.0F) : theme::kRaisedHover);
  ImGui::PushStyleColor(ImGuiCol_Button, fill);
  ImGui::PushStyleColor(ImGuiCol_ButtonHovered, hover);
  ImGui::PushStyleColor(ImGuiCol_ButtonActive, hover);
  ImGui::PushStyleColor(ImGuiCol_Text, primary ? ImVec4(0.05F, 0.06F, 0.08F, 1.0F) : ImVec4(1, 1, 1, 0.95F));
  const bool pressed = ImGui::Button(label, {width, 0.0F});
  ImGui::PopStyleColor(4);
  return pressed;
}

}  // namespace kirari::app::play
