// The settings menu's tooltips (panel_tip.h): split along the markers of both languages, then formatted.
#include "app/play/ui/menu/panel_tip.h"

#include <algorithm>
#include <array>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <imgui_internal.h>

#include "app/play/i18n/french_text.h"
#include "app/play/i18n/i18n.h"
#include "app/play/ui/menu/panel_rows.h"
#include "app/play/ui/menu/panel_state.h"
#include "app/play/ui/theme.h"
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

using theme::with_alpha;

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
  ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().text_secondary);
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
constexpr ImVec2 kTipPadding{14.0F, 12.0F};  // inner margins of the tooltip, in points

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
  // What the scroll shows of the item: under its hidden part, the arrow pointed at nothing.
  ImVec2 lo = ImGui::GetItemRectMin();
  ImVec2 hi = ImGui::GetItemRectMax();
  const ImRect& seen = ImGui::GetCurrentWindow()->ClipRect;
  lo.y = std::max(lo.y, seen.Min.y);
  hi.y = std::max(std::min(hi.y, seen.Max.y), lo.y);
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
  const float width = ImGui::GetFontSize() * kTipWrapEm + 2.0F * kTipPadding.x * theme::unit();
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

namespace {

// The setting's name without the ImGui identifier ("Cancel##engine").
std::string plain_name(const char* title) {
  if (title == nullptr) return {};
  const std::string_view whole(title);
  return std::string(whole.substr(0, whole.find("##")));
}

// The text of a tooltip, from its title to what applying takes.
void write_tip(const std::string& name, const TipParts& parts, Apply apply, std::string_view unavailable,
               std::span<const ChoiceLine> choices) {
  const auto gap = [] { ImGui::Dummy(ImVec2(0.0F, ImGui::GetFontSize() * 0.35F)); };
  bool first = true;
  if (!name.empty()) {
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
    bold(french_spaces(i18n::tr_format("Recommended: {}", parts.recommended)), theme::accent_text());
    first = false;
  }
  const auto* layout = static_cast<const State*>(ImGui::GetIO().UserData);
  if (apply != Apply::Live && (layout == nullptr || !layout->exporting)) {
    if (!first) gap();
    ImGui::PushStyleColor(ImGuiCol_Text, theme::colors().warn);
    ImGui::TextWrapped("%s",
                       french_spaces(apply == Apply::Reload ? i18n::tr("Applies by reloading the video.")
                                                            : i18n::tr("Applies by restarting the player."))
                           .c_str());
    ImGui::PopStyleColor();
  }
}

// The pane beside the settings keeps the last setting pointed at.
void explain(const std::string& name, std::string_view body, Apply apply, std::string_view unavailable,
             std::span<const ChoiceLine> choices) {
  Explained& kept = static_cast<State*>(ImGui::GetIO().UserData)->explained;
  if (kept.title == name && kept.unavailable == unavailable) return;
  kept = {.title = name, .body = std::string(body), .unavailable = std::string(unavailable)};
  kept.apply = static_cast<int>(apply);
  for (const ChoiceLine& choice : choices)
    kept.choices.emplace_back(std::string(choice.name), std::string(choice.text));
}

}  // namespace

void write_explained(const Explained& kept) {
  std::vector<ChoiceLine> choices;
  choices.reserve(kept.choices.size());
  for (const auto& [name, text] : kept.choices) choices.push_back({.name = name, .text = text});
  write_tip(kept.title, split_tip(kept.body), static_cast<Apply>(kept.apply), kept.unavailable, choices);
}

void tip(const char* title, std::string_view body, Apply apply, std::string_view unavailable,
         std::span<const ChoiceLine> choices) {
  // A theme with a row per setting writes the first sentence under its name.
  bool described = false;
  if (rows_open()) described = describe_row(split_tip(body).text, !unavailable.empty());
  // A combo box or a context menu open: the tooltip, placed under the setting, would cover them. The tooltip
  // closes as soon as the mouse leaves the setting: a tooltip held open let clicks through to the settings it
  // covers.
  if (ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel)) return;
  const auto* layout = static_cast<const State*>(ImGui::GetIO().UserData);
  if (layout != nullptr && layout->beside && rows_open()) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
      explain(plain_name(title), body, apply, unavailable, choices);
    return;
  }
  if (!ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled | ImGuiHoveredFlags_DelayNormal)) return;
  const TipParts parts = split_tip(body);
  // Nothing more than what the row already says.
  if (described && first_sentence(parts.text).size() + 1 >= parts.text.size() && choices.empty() &&
      unavailable.empty() && apply == Apply::Live && parts.speed.empty() && parts.quality.empty() &&
      parts.recommended.empty())
    return;
  const ImGuiID item = ImGui::GetItemID();
  const Anchor anchor = place_below_item();
  const float u = theme::unit();
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(kTipPadding.x * u, kTipPadding.y * u));
  ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(6.0F * u, 4.0F * u));
  ImGui::BeginTooltip();
  ImGui::PushTextWrapPos(ImGui::GetFontSize() * kTipWrapEm);
  write_tip(plain_name(title), parts, apply, unavailable, choices);
  ImGui::PopTextWrapPos();
  // From its text, not the window's: that one is only known a frame later, once the tooltip shows.
  const float written = ImGui::GetCursorPosY() - ImGui::GetStyle().ItemSpacing.y + kTipPadding.y * u;
  shown_tip() = {.item = item, .height = std::ceil(written)};
  ImGui::EndTooltip();
  ImGui::PopStyleVar(2);
  draw_arrow(anchor);
}

void tip(const char* body) {
  tip(nullptr, body == nullptr ? std::string_view() : std::string_view(body));
}

}  // namespace kirari::app::play::panel
