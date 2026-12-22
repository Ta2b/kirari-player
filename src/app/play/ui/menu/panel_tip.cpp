// The settings menu's tooltips (panel_tip.h): split along the markers of both languages, then formatted.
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
// The markers of both languages: the English texts and their translations (i18n_fr_*.cpp) write them this
// way.
constexpr std::array<Marker, 6> kMarkers{{
    {"Speed:", Field::Speed},
    {"Quality impact:", Field::Quality},
    {"Recommended:", Field::Recommended},
    {"Vitesse :", Field::Speed},
    {"Impact sur la qualité :", Field::Quality},  // i18n-ok: translation marker
    {"Recommandé :", Field::Recommended},         // i18n-ok: translation marker
}};

// A field's value, without the final period: "about −3 %".
std::string value_of(std::string_view s) {
  s = core::trim(s);
  if (s.ends_with('.')) s.remove_suffix(1);
  return std::string(core::trim(s));
}

// The next marker from `from`: its place and which one; npos if there are no more.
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

// A bold text: the bold font if the atlas has it, otherwise the text drawn twice one pixel apart.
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

// "Speed: about −3 %": the field's name in grey, its value in bright.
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
        // The recommendation stops at its first sentence; the rest ("RIFE only.") goes below.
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

constexpr float kTipWrapEm = 28.0F;          // width of the tooltip's text, in font sizes
constexpr ImVec2 kTipPadding{14.0F, 12.0F};  // inner margins of the tooltip

// The height the last tooltip took, and the item it was for: known from the second frame a tooltip shows.
struct ShownTip {
  ImGuiID item = 0;
  float height = 0.0F;
};
ShownTip& shown_tip() {
  static ShownTip shown;
  return shown;
}

// The tooltip under the hovered item, or above it, on the side where it fits whole (its height measured on
// the previous frame); returns the tip of the arrow. Too tall for either side: on the roomier one, kept in
// the window, so that the "Recommended" line at its end stays visible.
struct Anchor {
  ImVec2 tip;
  bool above = false;
};
Anchor place_below_item() {
  const ImVec2 lo = ImGui::GetItemRectMin();
  const ImVec2 hi = ImGui::GetItemRectMax();
  const float arrow = ImGui::GetFontSize() * 0.5F;
  const ImGuiViewport* view = ImGui::GetMainViewport();
  const float top = view->WorkPos.y + arrow;
  const float bottom = view->WorkPos.y + view->WorkSize.y - arrow;
  const float room_below = bottom - (hi.y + arrow);
  const float room_above = lo.y - arrow - top;
  const ImGuiID item = ImGui::GetItemID();
  const float height = item != 0 && shown_tip().item == item ? shown_tip().height : 0.0F;
  bool above = hi.y > view->WorkPos.y + view->WorkSize.y * 0.6F;
  if (height > 0.0F) {
    if (height <= room_below) {
      above = false;
    } else if (height <= room_above) {
      above = true;
    } else {
      above = room_above > room_below;
    }
  }
  const float x = std::min(lo.x + arrow * 3.0F, (lo.x + hi.x) * 0.5F);
  // The tooltip stays in the window: a setting of the right column pushed it off the screen. Its width is at
  // most that of the wrap (kTipWrapEm) and its margins; the arrow keeps its place.
  const float width = ImGui::GetFontSize() * kTipWrapEm + 2.0F * kTipPadding.x;
  const float margin = arrow;
  const float right = view->WorkPos.x + view->WorkSize.x - margin;
  const float left = std::max(view->WorkPos.x + margin, std::min(lo.x, right - width));
  float y = above ? lo.y - arrow : hi.y + arrow;
  if (height > 0.0F) y = above ? std::max(y, top + height) : std::min(y, std::max(top, bottom - height));
  ImGui::SetNextWindowPos(ImVec2(left, y), ImGuiCond_Always, ImVec2(0.0F, above ? 1.0F : 0.0F));
  return {.tip = ImVec2(x, above ? lo.y - 1.0F : hi.y + 1.0F), .above = above};
}

// The tooltip's arrow towards the item, in the foreground, the colour of the tooltip's background.
void draw_arrow(const Anchor& anchor) {
  const float arrow = ImGui::GetFontSize() * 0.5F;
  const float base = anchor.above ? anchor.tip.y - arrow : anchor.tip.y + arrow;
  ImGui::GetForegroundDrawList()->AddTriangleFilled(anchor.tip, ImVec2(anchor.tip.x - arrow, base),
                                                    ImVec2(anchor.tip.x + arrow, base),
                                                    ImGui::GetColorU32(ImGuiCol_PopupBg));
}

}  // namespace

void tip(const char* title, std::string_view body, Apply apply, std::string_view unavailable) {
  tip(title, body, apply, unavailable, {});
}

void tip(const char* title, std::string_view body, Apply apply, std::string_view unavailable,
         std::span<const ChoiceLine> choices) {
  // A combo box or a context menu open: the tooltip, placed under the setting, would cover them. The tooltip
  // closes as soon as the mouse leaves the setting: a tooltip held open let clicks through to the settings it
  // covers.
  if (ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel)) return;
  if (!ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayNormal)) return;
  const TipParts parts = split_tip(body);
  const ImGuiID item = ImGui::GetItemID();
  const Anchor anchor = place_below_item();
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, kTipPadding);
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(6.0F, 4.0F));
  ImGui::BeginTooltip();
  ImGui::PushTextWrapPos(ImGui::GetFontSize() * kTipWrapEm);
  const auto gap = [] { ImGui::Dummy(ImVec2(0.0F, ImGui::GetFontSize() * 0.35F)); };
  bool first = true;
  if (title != nullptr && *title != '\0') {
    // The setting's name without the ImGui identifier ("Cancel##engine").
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
  const auto* layout = static_cast<const State*>(ImGui::GetIO().UserData);
  if (apply != Apply::Live && (layout == nullptr || !layout->exporting)) {
    if (!first) gap();
    ImGui::PushStyleColor(ImGuiCol_Text, kTipAmber);
    ImGui::TextWrapped("%s",
                       french_spaces(apply == Apply::Reload ? i18n::tr("Applies by reloading the video.")
                                                            : i18n::tr("Applies by restarting the player."))
                           .c_str());
    ImGui::PopStyleColor();
  }
  ImGui::PopTextWrapPos();
  shown_tip() = {.item = item, .height = ImGui::GetWindowHeight()};
  ImGui::EndTooltip();
  ImGui::PopStyleVar(2);
  draw_arrow(anchor);
}

void tip(const char* body) {
  tip(nullptr, body == nullptr ? std::string_view() : std::string_view(body));
}

}  // namespace kirari::app::play::panel
