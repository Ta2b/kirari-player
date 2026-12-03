// Les commandes du menu à la manière de Dolphin : un réglage qui n'est plus à sa valeur par défaut s'écrit en
// gras, et un clic droit l'y ramène ; un élément grisé dit pourquoi dans son infobulle ; un curseur nomme ses
// deux bouts. La référence (la valeur par défaut) vient de l'appelant : PlaySettings{} pour le menu.
#pragma once

#include <span>
#include <string>
#include <string_view>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/menu/panel_state.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/menu/panel_tip.h"

namespace kirari::app::play::panel {

// L'infobulle d'un réglage : son nom, son texte (split_tip), ce qu'il demande pour s'appliquer, et pourquoi
// il est grisé (vide : actif).
struct Tip {
  const char* title = nullptr;
  std::string_view body;
  Apply apply = Apply::Live;
  std::string_view unavailable;
};

// La police grasse pendant la vie de l'objet, si modified et si l'atlas l'a.
class BoldIf {
 public:
  explicit BoldIf(bool modified) {
    const auto* s = static_cast<const State*>(ImGui::GetIO().UserData);
    pushed_ = modified && s != nullptr && s->bold != nullptr;
    if (pushed_) ImGui::PushFont(s->bold, 0.0F);
  }
  ~BoldIf() {
    if (pushed_) ImGui::PopFont();
  }
  BoldIf(const BoldIf&) = delete;
  BoldIf& operator=(const BoldIf&) = delete;

 private:
  bool pushed_ = false;
};

// Le clic droit sur le dernier élément, quand sa valeur n'est plus celle par défaut : « Rétablir la valeur
// par défaut ». Rend vrai si la valeur a été rétablie.
template <class T>
bool reset_on_right_click(T& value, const T& reference) {
  if (value == reference) return false;
  bool reset = false;
  if (ImGui::BeginPopupContextItem()) {
    if (ImGui::MenuItem(i18n::tr("Reset to default"))) {
      value = reference;
      reset = true;
    }
    ImGui::EndPopup();
  }
  return reset;
}

// La raison du grisé quand ok est faux, sinon rien : Tip::unavailable.
inline std::string_view unless(bool ok, const char* why) {
  return ok ? std::string_view() : std::string_view(why);
}

// Une case : en gras hors de sa valeur par défaut, rétablie au clic droit, grisée avec sa raison dans
// l'infobulle quand tip.unavailable est donné. Rend vrai si la valeur a changé.
inline bool check(const char* label, bool& value, bool reference, const Tip& tip) {
  note_row(label);
  const bool disabled = !tip.unavailable.empty();
  ImGui::BeginDisabled(disabled);
  bool changed = false;
  {
    const BoldIf bold(value != reference);
    const GreyIfDisabled grey;
    changed = ImGui::Checkbox(label, &value);
  }
  ImGui::EndDisabled();
  if (!disabled) changed = reset_on_right_click(value, reference) || changed;
  if (!tip.body.empty() || !tip.unavailable.empty())
    panel::tip(tip.title != nullptr ? tip.title : label, tip.body, tip.apply, tip.unavailable);
  return changed;
}

// Les deux bouts du dernier curseur, en petit et en gris sous son rail : « Désactivé » à gauche, « Fort » à
// droite.
inline void slider_ends(const char* low, const char* high) {
  const ImVec2 lo = ImGui::GetItemRectMin();
  const ImVec2 hi = ImGui::GetItemRectMax();
  const float size = ImGui::GetFontSize() * 0.8F;
  ImFont* font = ImGui::GetFont();
  const ImU32 color = ImGui::GetColorU32(ImGuiCol_TextDisabled);
  const float right = font->CalcTextSizeA(size, 1e9F, 0.0F, high).x;
  ImDrawList* draw = ImGui::GetWindowDrawList();
  draw->AddText(font, size, ImVec2(lo.x, hi.y), color, low);
  draw->AddText(font, size, ImVec2(hi.x - right, hi.y), color, high);
  ImGui::Dummy(ImVec2(0.0F, size));
}

// Des boutons accolés pour deux ou trois choix courts, à la place d'une liste ou d'une case : le choix en
// cours en couleur de bouton enfoncé, le libellé à gauche (left), en gras hors de reference. Le groupe est
// le dernier élément : l'infobulle qui suit le couvre entier. Rend vrai si le choix a changé.
inline bool segmented(const char* label, int& chosen, int reference, std::span<const char* const> names) {
  const std::string id = left(label);
  const BoldIf bold(chosen != reference);
  const ImGuiStyle& style = ImGui::GetStyle();
  const float each =
      (ImGui::GetContentRegionAvail().x - style.ItemInnerSpacing.x * static_cast<float>(names.size() - 1)) /
      static_cast<float>(names.size());
  bool changed = false;
  ImGui::PushID(id.c_str());
  const GreyIfDisabled grey;
  ImGui::BeginGroup();
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (i > 0) ImGui::SameLine(0.0F, style.ItemInnerSpacing.x);
    const bool on = static_cast<int>(i) == chosen;
    if (on) ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetColorU32(ImGuiCol_ButtonActive));
    if (ImGui::Button(names[i], ImVec2(each, 0.0F)) && !on) {
      chosen = static_cast<int>(i);
      changed = true;
    }
    if (on) ImGui::PopStyleColor();
  }
  ImGui::EndGroup();
  ImGui::PopID();
  return changed;
}

}  // namespace kirari::app::play::panel
