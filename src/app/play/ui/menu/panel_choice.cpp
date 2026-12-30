// Adjacent buttons and swatches (panel_choice.h).
#include "app/play/ui/menu/panel_choice.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <string_view>

#include <imgui_internal.h>

#include "app/play/i18n/french_text.h"
#include "app/play/i18n/i18n.h"
#include "app/play/ui/hover_ink.h"
#include "app/play/ui/menu/panel_fields.h"
#include "app/play/ui/menu/panel_rows.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play::panel {
namespace {

constexpr float kLeastPad = 6.0F;   // on each side of a name, in points, when the place is short
constexpr float kStar = 4.5F;       // the radius of the star of an advised choice, in points
constexpr float kStarGap = 4.0F;    // before it
constexpr float kRowShare = 0.62F;  // of a row, for a field beside its name
constexpr float kSwatch = 20.0F;    // the side of a swatch, in points
constexpr float kSwatchGap = 7.0F;

bool boxed() {
  return ImGui::GetIO().UserData != nullptr && group_open();
}

std::string shown_name(const char* label) {
  return french_spaces(std::string(label, ImGui::FindRenderedTextEnd(label)));
}

float gap() {
  return theme::look().segments.fill ? 4.0F * theme::unit() : theme::look().segments.gap * theme::unit();
}

// The widths of the buttons: equal when every name fits in its share, otherwise each as wide as its name and
// an equal part of what is left.
std::array<float, kMostSegments> shares(std::span<const Choice> choices, float room) {
  std::array<float, kMostSegments> widths{};
  const auto count = static_cast<float>(choices.size());
  const float free = room - gap() * (count - 1.0F);
  float names = 0.0F;
  float widest = 0.0F;
  for (std::size_t i = 0; i < choices.size(); ++i) {
    widths[i] = name_width(choices[i]);
    names += widths[i];
    widest = std::max(widest, widths[i]);
  }
  const bool equal = widest + 2.0F * kLeastPad * theme::unit() <= free / count;
  for (std::size_t i = 0; i < choices.size(); ++i)
    widths[i] = equal ? free / count : widths[i] + (free - names) / count;
  return widths;
}

bool greyed() {
  return (ImGui::GetCurrentContext()->CurrentItemFlags & ImGuiItemFlags_Disabled) != 0;
}

}  // namespace

// --- Where the field goes ---

Spot spot_for(const char* label, float least) {
  if (!boxed()) return least <= ImGui::CalcItemWidth() ? Spot::Beside : Spot::Nowhere;
  if (rows_open()) {
    const float whole = row_width();
    if (least <= std::max(field_width(), whole * kRowShare)) return Spot::Beside;
    return least <= whole ? Spot::Under : Spot::Nowhere;
  }
  const float whole = ImGui::GetContentRegionAvail().x;
  if (least <= whole - label_end(shown_name(label))) return Spot::Beside;
  return least <= whole ? Spot::Under : Spot::Nowhere;
}

std::string field_at(const char* label, Spot spot, float least, bool modified) {
  const BoldIf bold(modified);
  if (spot != Spot::Under || !boxed()) {
    if (!boxed() || !rows_open()) return left(label);
    note_row(label);
    next_row();
    row_name(shown_name(label), std::max(field_width(), least));
    return "##" + std::string(label);
  }
  note_row(label);
  const std::string name = shown_name(label);
  if (rows_open()) {
    next_row();
    row_name_above(name);
    return "##" + std::string(label);
  }
  // A little under the rule of the box, as the text of a control is.
  ImGui::SetCursorPosY(ImGui::GetCursorPosY() + ImGui::GetStyle().FramePadding.y * 0.5F);
  ImGui::TextUnformatted(name.c_str());
  // Closer to its field than to the setting above.
  ImGui::SetCursorPosY(ImGui::GetCursorPosY() - ImGui::GetStyle().ItemSpacing.y * 0.5F);
  return "##" + std::string(label);
}

float field_room() {
  return boxed() ? ImGui::GetContentRegionAvail().x : ImGui::CalcItemWidth();
}

// --- Buttons ---

float segments_least(std::span<const Choice> choices) {
  float width = gap() * static_cast<float>(choices.size() - 1);
  for (const Choice& each : choices) width += name_width(each) + 2.0F * kLeastPad * theme::unit();
  return width + 2.0F * theme::look().segments.pad * theme::unit();
}

float name_width(const Choice& choice) {
  return label_width(choice.name) + (choice.advised ? (kStarGap + 2.0F * kStar) * theme::unit() : 0.0F);
}

void advised_star(float right, float middle, ImVec4 color) {
  const float radius = kStar * theme::unit();
  std::array<ImVec2, 10> points{};
  for (std::size_t i = 0; i < points.size(); ++i) {
    const float angle = (static_cast<float>(i) * 0.2F - 0.5F) * std::numbers::pi_v<float>;
    const float reach = i % 2 == 0 ? radius : radius * 0.45F;
    points[i] = {right - radius + reach * std::cos(angle), middle + reach * std::sin(angle)};
  }
  ImGui::GetWindowDrawList()->AddConcavePolyFilled(points.data(), static_cast<int>(points.size()),
                                                   ImGui::GetColorU32(color));
  // What the star says, for the menu read as text (ImGui's log).
  ImGui::LogText("%s", i18n::tr(" (recommended)"));
}

bool segments(const std::string& id, int& chosen, std::span<const Choice> choices, float room, bool whole) {
  if (choices.size() > kMostSegments) choices = choices.first(kMostSegments);
  if (!theme::look().segments.fill) return parts(id, chosen, choices, room, whole);
  const std::array<float, kMostSegments> widths = shares(choices, room);
  bool changed = false;
  ImGui::PushID(id.c_str());
  const GreyIfDisabled grey;
  // The current choice can be seen even when greyed, without an accent (GreyIfDisabled).
  const ImVec4 lit =
      greyed() ? theme::colors().raised_active : ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive);
  ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, {0.0F, ImGui::GetStyle().FramePadding.y});
  ImGui::BeginGroup();
  for (std::size_t i = 0; i < choices.size(); ++i) {
    if (i > 0) ImGui::SameLine(0.0F, gap());
    const bool on = static_cast<int>(i) == chosen;
    ImGui::BeginDisabled(!choices[i].offered);
    // The hovered current choice stays lit, a touch lighter: the common hover made it look turned off.
    if (on) ImGui::PushStyleColor(ImGuiCol_Button, lit);
    if (on) ImGui::PushStyleColor(ImGuiCol_ButtonHovered, inked(theme::mix(lit, theme::accent(), 0.3F)));
    // Centred with its star, which ImGui does not know of.
    const float free = widths[i] - label_width(choices[i].name);
    const float before = (widths[i] - name_width(choices[i])) * 0.5F;
    ImGui::PushStyleVar(ImGuiStyleVar_ButtonTextAlign, {free > 0.0F ? before / free : 0.5F, 0.5F});
    if (ImGui::Button(choices[i].name, {widths[i], 0.0F}) && !on) {
      chosen = static_cast<int>(i);
      changed = true;
    }
    ImGui::PopStyleVar();
    if (choices[i].advised)
      advised_star(ImGui::GetItemRectMax().x - before,
                   (ImGui::GetItemRectMin().y + ImGui::GetItemRectMax().y) * 0.5F,
                   on ? theme::colors().on_chosen : theme::colors().good);
    if (on) ImGui::PopStyleColor(2);
    ImGui::EndDisabled();
  }
  ImGui::EndGroup();
  ImGui::PopStyleVar();
  ImGui::PopID();
  return changed;
}

bool labelled_segments(const char* label, Spot spot, int& chosen, std::span<const Choice> choices,
                       bool modified) {
  const std::string id = field_at(label, spot, segments_least(choices), modified);
  if (boxed()) return segments(id, chosen, choices, field_room(), spot == Spot::Under);
  ImGui::BeginGroup();
  const bool changed = segments("##" + id, chosen, choices, field_room(), true);
  ImGui::SameLine(0.0F, ImGui::GetStyle().ItemInnerSpacing.x);
  ImGui::AlignTextToFramePadding();
  {
    const BoldIf bold(modified);
    ImGui::TextUnformatted(shown_name(label).c_str());
  }
  ImGui::EndGroup();
  return changed;
}

// --- Swatches ---

int swatches(const char* label, std::span<const ImVec4> colors, int chosen, bool more, const char* said,
             bool modified) {
  // Outside a box the name of the setting comes after its field: it takes the place of the colour's.
  const std::string name = shown_name(label);
  if (!boxed()) said = name.c_str();
  const float u = theme::unit();
  const float step = (kSwatch + kSwatchGap) * u;
  const std::size_t count = colors.size() + (more ? 1U : 0U);
  const float circles = step * static_cast<float>(count) - kSwatchGap * u;
  const float after = said != nullptr ? ImGui::CalcTextSize(said).x + ImGui::GetStyle().ItemSpacing.x : 0.0F;
  const Spot spot = spot_for(label, circles + after) == Spot::Beside ? Spot::Beside : Spot::Under;
  const std::string id = field_at(label, spot, circles + after, modified);
  ImVec2 at = ImGui::GetCursorScreenPos();
  if (rows_open() && spot == Spot::Beside) at.x += std::max(field_room() - circles - after, 0.0F);
  const float tall = ImGui::GetFrameHeight();
  ImDrawList* list = ImGui::GetWindowDrawList();
  const float radius = kSwatch * u * 0.5F;
  int pressed = -1;
  ImGui::PushID(id.c_str());
  ImGui::SetCursorScreenPos(at);
  ImGui::BeginGroup();
  float x = at.x;
  if (said != nullptr && rows_open()) {  // against the right edge, the circles do not move with the name
    ImGui::SetCursorScreenPos({x, at.y});
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(said);
    x += after;
  }
  for (std::size_t i = 0; i < count; ++i, x += step) {
    ImGui::SetCursorScreenPos({x, at.y});
    ImGui::PushID(static_cast<int>(i));
    if (ImGui::InvisibleButton("##swatch", {kSwatch * u, tall})) pressed = static_cast<int>(i);
    ImGui::PopID();
    const bool hovered = ImGui::IsItemHovered();
    const ImVec2 middle{x + radius, at.y + tall * 0.5F};
    const ImU32 ink = ImGui::GetColorU32(theme::colors().text);
    if (i == colors.size()) {
      const float arm = radius * 0.45F;
      list->AddCircle(middle, radius - u, ImGui::GetColorU32(theme::colors().text_secondary), 0, 1.0F * u);
      const ImU32 cross = hovered ? ink : ImGui::GetColorU32(theme::colors().text_secondary);
      list->AddLine({middle.x - arm, middle.y}, {middle.x + arm, middle.y}, cross, 1.5F * u);
      list->AddLine({middle.x, middle.y - arm}, {middle.x, middle.y + arm}, cross, 1.5F * u);
      continue;
    }
    const bool on = static_cast<int>(i) == chosen;
    list->AddCircleFilled(middle, on ? radius * 0.62F : radius * (hovered ? 0.92F : 0.82F),
                          ImGui::GetColorU32(colors[i]));
    // The rim: a black swatch is seen on a dark menu too.
    list->AddCircle(middle, on ? radius - u : radius * (hovered ? 0.92F : 0.82F),
                    on ? ink : ImGui::GetColorU32(theme::with_alpha(theme::colors().text, 0.35F)), 0,
                    (on ? 2.0F : 1.0F) * u);
  }
  if (said != nullptr && !rows_open()) {
    ImGui::SetCursorScreenPos({x - kSwatchGap * u + ImGui::GetStyle().ItemSpacing.x, at.y});
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(said);
  }
  ImGui::EndGroup();
  ImGui::PopID();
  return pressed;
}

}  // namespace kirari::app::play::panel
