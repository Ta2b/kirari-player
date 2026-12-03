// Les infobulles du menu des paramètres (panel_tip.h) : découpe selon les repères des deux langues, puis
// mise en forme.
#include "app/play/ui/menu/panel_tip.h"

#include <algorithm>
#include <array>
#include <span>
#include <string>
#include <string_view>

#include <imgui.h>

#include "app/play/i18n/french_text.h"
#include "app/play/i18n/i18n.h"
#include "app/play/ui/menu/panel_state.h"
#include "core/text.h"

namespace kirari::app::play::panel {
namespace {

enum class Field : std::uint8_t { Speed, Quality, Recommended };
struct Marker {
  std::string_view text;
  Field field;
};
// Les repères des deux langues : les textes anglais et leurs traductions (i18n_fr_*.cpp) les écrivent ainsi.
constexpr std::array<Marker, 6> kMarkers{{
    {"Speed:", Field::Speed},
    {"Quality impact:", Field::Quality},
    {"Recommended:", Field::Recommended},
    {"Vitesse :", Field::Speed},
    {"Impact sur la qualité :", Field::Quality},  // i18n-ok : repère des traductions
    {"Recommandé :", Field::Recommended},         // i18n-ok : repère des traductions
}};

// La valeur d'un champ, sans le point final : « environ −3 % ».
std::string value_of(std::string_view s) {
  s = core::trim(s);
  if (s.ends_with('.')) s.remove_suffix(1);
  return std::string(core::trim(s));
}

// Le prochain repère à partir de `from` : sa place et lequel ; npos s'il n'y en a plus.
std::pair<std::size_t, const Marker*> next_marker(std::string_view text, std::size_t from) {
  std::size_t best = std::string_view::npos;
  const Marker* found = nullptr;
  for (const Marker& marker : kMarkers) {
    const std::size_t at = text.find(marker.text, from);
    if (at < best) {
      best = at;
      found = &marker;
    }
  }
  return {best, found};
}

ImVec4 with_alpha(ImVec4 c, float a) {
  c.w = a;
  return c;
}

constexpr ImVec4 kTipKey{0.62F, 0.64F, 0.70F, 1.0F};
constexpr ImVec4 kTipBlue{0.45F, 0.70F, 1.0F, 1.0F};
constexpr ImVec4 kTipAmber{1.0F, 0.76F, 0.40F, 1.0F};

// Un texte en gras : la police grasse si l'atlas l'a, sinon le texte tracé deux fois à un pixel d'écart.
void bold(const std::string& text, ImVec4 color) {
  const State* state = static_cast<const State*>(ImGui::GetIO().UserData);
  ImGui::PushStyleColor(ImGuiCol_Text, color);
  if (state != nullptr && state->bold != nullptr) {
    ImGui::PushFont(state->bold, 0.0F);
    ImGui::TextWrapped("%s", text.c_str());
    ImGui::PopFont();
  } else {
    const ImVec2 at = ImGui::GetCursorScreenPos();
    ImGui::TextWrapped("%s", text.c_str());
    const float wrap = ImGui::GetContentRegionAvail().x;
    ImGui::GetWindowDrawList()->AddText(ImGui::GetFont(), ImGui::GetFontSize(), ImVec2(at.x + 1.0F, at.y),
                                        ImGui::GetColorU32(color), text.c_str(), nullptr, wrap);
  }
  ImGui::PopStyleColor();
}

// « Vitesse : environ −3 % » : le nom du champ en gris, sa valeur en clair.
void field_line(const char* key, const std::string& value) {
  if (value.empty()) return;
  ImGui::PushStyleColor(ImGuiCol_Text, kTipKey);
  ImGui::TextUnformatted(french_spaces(key).c_str());
  ImGui::PopStyleColor();
  ImGui::SameLine(0.0F, ImGui::GetStyle().ItemInnerSpacing.x);
  ImGui::TextWrapped("%s", french_spaces(value).c_str());
}

}  // namespace

TipParts split_tip(std::string_view text) {
  TipParts parts;
  auto [at, marker] = next_marker(text, 0);
  parts.text = std::string(core::trim(text.substr(0, at)));
  while (marker != nullptr) {
    const std::size_t start = at + marker->text.size();
    const auto [next, next_mark] = next_marker(text, start);
    std::string_view value =
        text.substr(start, next == std::string_view::npos ? text.size() - start : next - start);
    switch (marker->field) {
      case Field::Speed:
        parts.speed = value_of(value);
        break;
      case Field::Quality:
        parts.quality = value_of(value);
        break;
      case Field::Recommended: {
        // La recommandation s'arrête à sa première phrase ; la suite (« RIFE seulement. ») va dessous.
        value = core::trim(value);
        const std::size_t end = value.find(". ");
        parts.recommended = value_of(value.substr(0, end));
        if (end != std::string_view::npos) parts.after = std::string(core::trim(value.substr(end + 1)));
        break;
      }
    }
    at = next;
    marker = next_mark;
  }
  return parts;
}

namespace {

constexpr float kTipWrapEm = 28.0F;          // largeur du texte de la bulle, en tailles de police
constexpr ImVec2 kTipPadding{14.0F, 12.0F};  // marges intérieures de la bulle

// La bulle sous l'élément survolé, ou au-dessus dans le bas de l'écran ; rend la pointe de la flèche.
struct Anchor {
  ImVec2 tip;
  bool above = false;
};
Anchor place_below_item() {
  const ImVec2 lo = ImGui::GetItemRectMin();
  const ImVec2 hi = ImGui::GetItemRectMax();
  const float arrow = ImGui::GetFontSize() * 0.5F;
  const ImGuiViewport* view = ImGui::GetMainViewport();
  const bool above = hi.y > view->WorkPos.y + view->WorkSize.y * 0.6F;
  const float x = std::min(lo.x + arrow * 3.0F, (lo.x + hi.x) * 0.5F);
  // La bulle reste dans la fenêtre : un réglage de la colonne de droite la poussait hors de l'écran. Sa
  // largeur est au plus celle du retour à la ligne (kTipWrapEm) et de ses marges ; la flèche garde sa place.
  const float width = ImGui::GetFontSize() * kTipWrapEm + 2.0F * kTipPadding.x;
  const float margin = arrow;
  const float right = view->WorkPos.x + view->WorkSize.x - margin;
  const float left = std::max(view->WorkPos.x + margin, std::min(lo.x, right - width));
  ImGui::SetNextWindowPos(ImVec2(left, above ? lo.y - arrow : hi.y + arrow), ImGuiCond_Always,
                          ImVec2(0.0F, above ? 1.0F : 0.0F));
  return {.tip = ImVec2(x, above ? lo.y - 1.0F : hi.y + 1.0F), .above = above};
}

// La flèche de la bulle vers l'élément, au premier plan, de la couleur du fond de la bulle.
void draw_arrow(const Anchor& anchor) {
  const float arrow = ImGui::GetFontSize() * 0.5F;
  const float base = anchor.above ? anchor.tip.y - arrow : anchor.tip.y + arrow;
  ImGui::GetForegroundDrawList()->AddTriangleFilled(anchor.tip, ImVec2(anchor.tip.x - arrow, base),
                                                    ImVec2(anchor.tip.x + arrow, base),
                                                    ImGui::GetColorU32(ImGuiCol_PopupBg));
}

// La bulle ouverte à l'image précédente : la souris peut passer de l'élément à la bulle sans la fermer, pour
// lire une longue explication (comme chez Dolphin). La zone couvre l'élément, la flèche et la bulle.
struct OpenTip {
  ImGuiID item = 0;
  ImVec2 min;
  ImVec2 max;
  int frame = -2;
};
OpenTip& open_tip() {
  static OpenTip open;
  return open;
}

bool keeps_open(ImGuiID item) {
  const OpenTip& open = open_tip();
  if (item == 0 || open.item != item || open.frame < ImGui::GetFrameCount() - 1) return false;
  const ImVec2 mouse = ImGui::GetIO().MousePos;
  return mouse.x >= open.min.x && mouse.x <= open.max.x && mouse.y >= open.min.y && mouse.y <= open.max.y;
}

}  // namespace

void tip(const char* title, std::string_view body, Apply apply, std::string_view unavailable) {
  tip(title, body, apply, unavailable, {});
}

void tip(const char* title, std::string_view body, Apply apply, std::string_view unavailable,
         std::span<const ChoiceLine> choices) {
  const ImGuiID item = ImGui::GetItemID();
  // Une liste déroulante ou un menu contextuel ouverts : la bulle, placée sous le réglage, les couvrirait
  // (la liste s'ouvre au même endroit, et la souris qui y entre garderait la bulle ouverte).
  if (ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel)) {
    open_tip() = {};
    return;
  }
  if (!ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayNormal) &&
      !keeps_open(item))
    return;
  const ImVec2 item_min = ImGui::GetItemRectMin();
  const ImVec2 item_max = ImGui::GetItemRectMax();
  const TipParts parts = split_tip(body);
  const Anchor anchor = place_below_item();
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, kTipPadding);
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(6.0F, 4.0F));
  ImGui::BeginTooltip();
  ImGui::PushTextWrapPos(ImGui::GetFontSize() * kTipWrapEm);
  const auto gap = [] { ImGui::Dummy(ImVec2(0.0F, ImGui::GetFontSize() * 0.35F)); };
  bool first = true;
  if (title != nullptr && *title != '\0') {
    // Le nom du réglage sans l'identifiant ImGui (« Annuler##moteur »).
    std::string name(title);
    if (const std::size_t hash = name.find("##"); hash != std::string::npos) name.resize(hash);
    bold(name, ImGui::GetStyleColorVec4(ImGuiCol_Text));
    first = false;
  }
  if (!parts.text.empty()) {
    if (!first) gap();
    ImGui::TextWrapped("%s", french_spaces(parts.text).c_str());
    first = false;
  }
  if (!choices.empty()) {
    if (!first) gap();
    for (const ChoiceLine& choice : choices) {
      bold(french_spaces(std::string(choice.name)), ImGui::GetStyleColorVec4(ImGuiCol_Text));
      ImGui::Indent(ImGui::GetFontSize() * 0.6F);
      ImGui::PushStyleColor(ImGuiCol_Text, with_alpha(ImGui::GetStyleColorVec4(ImGuiCol_Text), 0.85F));
      ImGui::TextWrapped("%s", french_spaces(std::string(choice.text)).c_str());
      ImGui::PopStyleColor();
      ImGui::Unindent(ImGui::GetFontSize() * 0.6F);
    }
    first = false;
  }
  if (!unavailable.empty()) {
    if (!first) gap();
    ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
    ImGui::TextWrapped("%s", french_spaces(i18n::tr_format("Unavailable: {}", unavailable)).c_str());
    ImGui::PopStyleColor();
    first = false;
  }
  if (!parts.speed.empty() || !parts.quality.empty()) {
    if (!first) gap();
    field_line(i18n::tr("Speed:"), parts.speed);
    field_line(i18n::tr("Quality impact:"), parts.quality);
    first = false;
  }
  if (!parts.after.empty()) {
    if (!first) gap();
    ImGui::PushStyleColor(ImGuiCol_Text, with_alpha(ImGui::GetStyleColorVec4(ImGuiCol_Text), 0.8F));
    ImGui::TextWrapped("%s", french_spaces(parts.after).c_str());
    ImGui::PopStyleColor();
    first = false;
  }
  if (!parts.recommended.empty()) {
    if (!first) gap();
    bold(french_spaces(i18n::tr_format("Recommended: {}", parts.recommended)), kTipBlue);
    first = false;
  }
  if (apply != Apply::Live) {
    if (!first) gap();
    ImGui::PushStyleColor(ImGuiCol_Text, kTipAmber);
    ImGui::TextWrapped("%s",
                       french_spaces(apply == Apply::Reload ? i18n::tr("Applies by reloading the video.")
                                                            : i18n::tr("Applies by restarting the player."))
                           .c_str());
    ImGui::PopStyleColor();
  }
  ImGui::PopTextWrapPos();
  const ImVec2 at = ImGui::GetWindowPos();
  const ImVec2 size = ImGui::GetWindowSize();
  open_tip() = {.item = item,
                .min = ImVec2(std::min(at.x, item_min.x), std::min(at.y, item_min.y)),
                .max = ImVec2(std::max(at.x + size.x, item_max.x), std::max(at.y + size.y, item_max.y)),
                .frame = ImGui::GetFrameCount()};
  ImGui::EndTooltip();
  ImGui::PopStyleVar(2);
  draw_arrow(anchor);
}

void tip(const char* body) {
  tip(nullptr, body == nullptr ? std::string_view() : std::string_view(body));
}

}  // namespace kirari::app::play::panel
