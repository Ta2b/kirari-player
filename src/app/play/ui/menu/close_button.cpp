// La croix du panneau des réglages, au survol rond (close_button.h).
#include "app/play/ui/menu/close_button.h"

#include <algorithm>

#include <imgui.h>
#include <imgui_internal.h>

namespace kirari::app::play::panel {

bool close_button() {
  ImGuiWindow* window = ImGui::GetCurrentWindow();
  const ImGuiStyle& style = ImGui::GetStyle();
  const float font = ImGui::GetFontSize();
  const ImRect title = window->TitleBarRect();
  // À la place exacte de la croix d'ImGui : un carré de la taille de la police, au bord droit du titre.
  const ImVec2 min{title.Max.x - style.FramePadding.x - font, title.Min.y + style.FramePadding.y};
  const ImRect box{min, {min.x + font, min.y + font}};
  const ImVec2 center = box.GetCenter();
  // Le disque déborde la croix sans toucher le haut ni le bord droit de la fenêtre.
  const float radius = std::min(
      {font * 0.85F, center.y - window->Pos.y - 1.0F, window->Pos.x + window->Size.x - center.x - 1.0F});
  const ImRect hit{{center.x - radius, center.y - radius}, {center.x + radius, center.y + radius}};
  const ImGuiID id = window->GetID("#CLOSE");
  ImGui::PushClipRect(window->Rect().Min, window->Rect().Max, false);
  bool pressed = false;
  if (ImGui::ItemAdd(hit, id)) {
    bool hovered = false;
    bool held = false;
    pressed = ImGui::ButtonBehavior(hit, id, &hovered, &held);
    ImDrawList* list = window->DrawList;
    // L'alpha du survol des boutons ronds de la barre (round_button, controls_draw.cpp).
    const float alpha = (hovered ? 0.14F : 0.0F) + (held ? 0.10F : 0.0F);
    if (alpha > 0.0F)
      list->AddCircleFilled(center, radius, ImGui::GetColorU32(ImVec4(1.0F, 1.0F, 1.0F, alpha)));
    // La croix elle-même, telle qu'ImGui la trace.
    const float extent = (font * 0.5F * 0.7071F) - 1.0F;
    const float thickness = std::max(1.0F, static_cast<float>(static_cast<int>(style._MainScale)));
    const ImU32 cross = ImGui::GetColorU32(ImGuiCol_Text);
    list->AddLine({center.x + extent, center.y + extent}, {center.x - extent, center.y - extent}, cross,
                  thickness);
    list->AddLine({center.x + extent, center.y - extent}, {center.x - extent, center.y + extent}, cross,
                  thickness);
  }
  ImGui::PopClipRect();
  return pressed;
}

}  // namespace kirari::app::play::panel
