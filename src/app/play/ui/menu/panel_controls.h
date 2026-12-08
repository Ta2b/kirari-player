// Les commandes du menu à la manière de Dolphin : un réglage qui n'est plus à sa valeur par défaut s'écrit en
// gras, et un clic droit l'y ramène ; un élément grisé dit pourquoi dans son infobulle ; un curseur nomme ses
// deux bouts. La référence (la valeur par défaut) vient de l'appelant : PlaySettings{} pour le menu.
#pragma once

#include <algorithm>
#include <array>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>

#include <imgui.h>

#include "app/play/i18n/i18n.h"
#include "app/play/ui/hover_ink.h"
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
// par défaut ». Rend vrai si la valeur a été rétablie. popup nomme le menu quand le dernier élément n'a pas
// d'identifiant (un groupe, comme les boutons de segmented) : sans lui, ImGui le refuse.
template <class T>
bool reset_on_right_click(T& value, const T& reference, const char* popup = nullptr) {
  if (value == reference) return false;
  bool reset = false;
  if (ImGui::BeginPopupContextItem(popup)) {
    if (ImGui::MenuItem(i18n::tr("Reset to default"))) {
      value = reference;
      reset = true;
    }
    ImGui::EndPopup();
  }
  return reset;
}

// Une liste déroulante, son libellé à gauche, en gras quand le réglage n'est plus à sa valeur par défaut :
// pour les listes que choice ne couvre pas (choix calculés, entrées en plus). Suivie de reset_on_right_click.
inline bool combo(const char* label, const char* preview, bool modified) {
  const BoldIf bold(modified);
  return ImGui::BeginCombo(left(label).c_str(), preview);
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
  // Le choix en cours se voit même grisé, sans accent (GreyIfDisabled) : le fond des boutons est un voile
  // blanc presque transparent, le choix en prend trois fois plus.
  const bool disabled = (ImGui::GetCurrentContext()->CurrentItemFlags & ImGuiItemFlags_Disabled) != 0;
  const ImVec4 base = ImGui::GetStyleColorVec4(ImGuiCol_Button);
  const ImVec4 lit = disabled ? ImVec4(base.x, base.y, base.z, std::min(1.0F, base.w * 3.0F))
                              : ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive);
  ImGui::BeginGroup();
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (i > 0) ImGui::SameLine(0.0F, style.ItemInnerSpacing.x);
    const bool on = static_cast<int>(i) == chosen;
    // Le choix en cours survolé reste allumé, un rien plus clair : le survol commun le faisait paraître
    // éteint.
    if (on) ImGui::PushStyleColor(ImGuiCol_Button, lit);
    if (on) ImGui::PushStyleColor(ImGuiCol_ButtonHovered, inked(theme::mix(lit, theme::accent(), 0.3F)));
    if (ImGui::Button(names[i], ImVec2(each, 0.0F)) && !on) {
      chosen = static_cast<int>(i);
      changed = true;
    }
    if (on) ImGui::PopStyleColor(2);
  }
  ImGui::EndGroup();
  ImGui::PopID();
  return changed;
}

// --- Un choix parmi plusieurs ---

// Un choix d'un réglage : sa valeur, son nom à l'écran, et ce qu'il fait et coûte (vide : rien à dire).
template <class T>
struct Option {
  T value;
  const char* name;
  std::string_view text = {};
};

// Un réglage à choix, à la manière de Dolphin, en un appel : deux ou trois choix courts deviennent des
// boutons accolés, davantage une liste ; en gras hors de reference, rétabli au clic droit, grisé avec sa
// raison (tip.unavailable), et l'infobulle explique chaque choix qui a un texte. Rend vrai si la valeur a
// changé.
template <class T>
bool choice(const char* label, T& value, const std::type_identity_t<T>& reference,
            std::type_identity_t<std::span<const Option<T>>> options, const Tip& tip) {
  const bool disabled = !tip.unavailable.empty();
  int at = 0;
  for (std::size_t i = 0; i < options.size(); ++i)
    if (options[i].value == value) at = static_cast<int>(i);
  int base = -1;
  for (std::size_t i = 0; i < options.size(); ++i)
    if (options[i].value == reference) base = static_cast<int>(i);
  // Des boutons quand chaque nom tient dans le sien, à côté du libellé : sinon une liste.
  const ImGuiStyle& style = ImGui::GetStyle();
  const float room =
      ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(label).x - 4.0F * style.ItemSpacing.x;
  bool short_names = options.size() <= 3;
  for (const Option<T>& option : options)
    short_names = short_names && ImGui::CalcTextSize(option.name).x + 4.0F * style.FramePadding.x <
                                     room / static_cast<float>(options.size());
  bool changed = false;
  ImGui::BeginDisabled(disabled);
  if (short_names) {
    std::array<const char*, 3> names{};
    for (std::size_t i = 0; i < options.size(); ++i) names[i] = options[i].name;
    changed = segmented(label, at, base, std::span<const char* const>(names.data(), options.size()));
  } else {
    const BoldIf bold(value != reference);
    const GreyIfDisabled grey;
    if (combo(label, options.empty() ? "" : options[static_cast<std::size_t>(at)].name)) {
      for (std::size_t i = 0; i < options.size(); ++i) {
        if (ImGui::Selectable(options[i].name, static_cast<int>(i) == at) && static_cast<int>(i) != at) {
          at = static_cast<int>(i);
          changed = true;
        }
      }
      ImGui::EndCombo();
    }
  }
  ImGui::EndDisabled();
  if (changed) value = options[static_cast<std::size_t>(at)].value;
  if (!disabled)
    changed = reset_on_right_click(value, reference, (std::string(label) + "##reset").c_str()) || changed;
  std::array<ChoiceLine, 16> lines{};
  std::size_t count = 0;
  for (const Option<T>& option : options)
    if (!option.text.empty() && count < lines.size())
      lines[count++] = {.name = option.name, .text = option.text};
  panel::tip(tip.title != nullptr ? tip.title : label, tip.body, tip.apply, tip.unavailable,
             std::span<const ChoiceLine>(lines.data(), count));
  return changed;
}

// Un curseur entier, en gras hors de reference, rétabli au clic droit, ses deux bouts nommés quand low et
// high sont donnés. Rend vrai si la valeur a changé.
inline bool slider(const char* label, int& value, int reference, int lo, int hi, const std::string& shown,
                   const Tip& tip, const char* low = nullptr, const char* high = nullptr) {
  const bool disabled = !tip.unavailable.empty();
  ImGui::BeginDisabled(disabled);
  bool changed = false;
  {
    const BoldIf bold(value != reference);
    changed = slider_int(left(label).c_str(), &value, lo, hi, shown);
  }
  ImGui::EndDisabled();
  live_preview();
  if (!disabled) changed = reset_on_right_click(value, reference) || changed;
  panel::tip(tip.title != nullptr ? tip.title : label, tip.body, tip.apply, tip.unavailable);
  if (low != nullptr && high != nullptr) slider_ends(low, high);
  return changed;
}

}  // namespace kirari::app::play::panel
