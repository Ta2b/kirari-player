// Adjacent buttons and swatches (panel_choice.h).
#include "app/play/ui/menu/panel_choice.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <string>
#include <unordered_map>

#include <imgui_internal.h>

#include "app/play/i18n/french_text.h"
#include "app/play/i18n/i18n.h"
#include "app/play/ui/menu/panel_rows.h"
#include "app/play/ui/menu/panel_style.h"
#include "app/play/ui/motion.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play::panel {
namespace {

constexpr float kLeastPad = 6.0F;   // on each side of a name, in points, when the place is short
constexpr float kStar = 4.5F;       // the radius of the star of an advised choice, in points
constexpr float kStarGap = 4.0F;    // before it
constexpr float kRowShare = 0.62F;  // of a row, for a field beside its name
constexpr float kSwatch = 20.0F;    // the side of a swatch, in points
constexpr float kSwatchGap = 7.0F;

std::string shown_name(const char* label) {
  return french_spaces(std::string(label, ImGui::FindRenderedTextEnd(label)));
}

bool greyed() {
  return (ImGui::GetCurrentContext()->CurrentItemFlags & ImGuiItemFlags_Disabled) != 0;
}

// What the track and the gaps take, beside the buttons.
float around(std::size_t count) {
  const theme::SegmentShape& shape = theme::look().segments;
  return (2.0F * shape.pad + shape.gap * static_cast<float>(count - 1)) * theme::unit();
}

// The width of the control when each button has that of the widest name, its margins included.
float even_width(std::span<const Choice> choices) {
  float widest = 0.0F;
  for (const Choice& each : choices) widest = std::max(widest, name_width(each));
  return (widest + 2.0F * ImGui::GetStyle().FramePadding.x) * static_cast<float>(choices.size()) +
         around(choices.size());
}

// The widths of the buttons: equal, which reads as one choice among equals, as long as the names keep a
// margin; otherwise each as wide as its name and an equal part of what is left.
std::array<float, kMostSegments> shares(std::span<const Choice> choices, float room) {
  std::array<float, kMostSegments> widths{};
  const auto count = static_cast<float>(choices.size());
  const float free = room - around(choices.size());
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

ImDrawFlags corners(bool first, bool last) {
  return (first ? ImDrawFlags_RoundCornersLeft : ImDrawFlags_None) |
         (last ? ImDrawFlags_RoundCornersRight : ImDrawFlags_None);
}

// The background of a part that stands alone (Material's connected buttons): the ends of the row are round,
// the current choice is round on all its sides.
void draw_lone_part(ImDrawList* list, const ImRect& box, bool on, bool first, bool last, ImU32 fill) {
  const theme::SegmentShape& shape = theme::look().segments;
  const float u = theme::unit();
  const float round = std::min(shape.round * u, box.GetHeight() * 0.5F);
  if (on || (first && last)) {
    list->AddRectFilled(box.Min, box.Max, fill, round);
    return;
  }
  const float middle = std::floor(box.GetCenter().x);
  list->AddRectFilled(box.Min, {middle, box.Max.y}, fill, first ? round : shape.part * u,
                      corners(true, false));
  list->AddRectFilled({middle, box.Min.y}, box.Max, fill, last ? round : shape.part * u,
                      corners(false, true));
}

// Where the background of the current choice is: it slides from one part to the next.
struct Lit {
  float left = 0.0F;
  float right = 0.0F;
};
Lit slide(ImGuiID id, Lit target) {
  static std::unordered_map<ImGuiID, Lit> known;
  const auto [at, fresh] = known.try_emplace(id, target);
  if (!fresh) {
    const float dt = ImGui::GetIO().DeltaTime;
    at->second.left = approach(at->second.left, target.left, dt, 26.0F);
    at->second.right = approach(at->second.right, target.right, dt, 26.0F);
  }
  return at->second;
}

}  // namespace

// --- Where the field goes ---

Spot spot_for(const char* label, float least) {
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
  if (spot != Spot::Under) {
    if (!rows_open()) return left(label);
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
  return ImGui::GetContentRegionAvail().x;
}

// --- Buttons ---

float segments_least(std::span<const Choice> choices) {
  float width = around(choices.size());
  for (const Choice& each : choices) width += name_width(each) + 2.0F * kLeastPad * theme::unit();
  return width;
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

namespace {

// The name of a choice in its button, with its star.
void draw_name(const Choice& choice, const ImRect& box, bool on, bool greyed) {
  const theme::SegmentShape& shape = theme::look().segments;
  const char* const end = ImGui::FindRenderedTextEnd(choice.name);
  const float height = ImGui::CalcTextSize(choice.name, end).y;
  const float wide = name_width(choice);
  const ImVec2 middle = box.GetCenter();
  const ImVec4 rest = shape.off.w > 0.0F ? shape.off : theme::colors().text;
  const ImVec4 ink = !choice.offered ? theme::colors().text_disabled : on && !greyed ? shape.on_lit : rest;
  ImGui::GetWindowDrawList()->AddText(
      {std::round(middle.x - wide * 0.5F), std::round(middle.y - height * 0.5F)}, ImGui::GetColorU32(ink),
      choice.name, end);
  ImGui::LogText(" [ %.*s ]", static_cast<int>(end - choice.name), choice.name);
  if (choice.advised) advised_star(middle.x + wide * 0.5F, middle.y, on ? ink : theme::colors().good);
}

// The button the Tab key reaches: the current choice, or the first one offered when it is not.
std::size_t tab_stop(std::span<const Choice> choices, int chosen) {
  const auto current = static_cast<std::size_t>(std::max(chosen, 0));
  if (current < choices.size() && choices[current].offered) return current;
  for (std::size_t i = 0; i < choices.size(); ++i)
    if (choices[i].offered) return i;
  return 0;
}

}  // namespace

bool segments(const std::string& id, int& chosen, std::span<const Choice> choices, float room, bool whole) {
  choices = choices.first(std::min(choices.size(), kMostSegments));
  const theme::SegmentShape& shape = theme::look().segments;
  const float u = theme::unit();
  ImDrawList* list = ImGui::GetWindowDrawList();
  const float height = ImGui::GetFrameHeight();
  const float width = whole ? room : std::min(even_width(choices), room);
  const std::array<float, kMostSegments> widths = shares(choices, width);
  ImVec2 at = ImGui::GetCursorScreenPos();
  if (rows_open()) at.x += room - width;
  const bool off = greyed();
  const ImVec4 lit = off ? theme::colors().raised_active : shape.lit;
  const bool track = shape.track.w > 0.0F;
  if (track) {
    list->AddRectFilled(at, {at.x + width, at.y + height}, ImGui::GetColorU32(shape.track), shape.round * u);
    if (theme::look().frame_edge > 0.0F)
      list->AddRect(at, {at.x + width, at.y + height}, ImGui::GetColorU32(theme::colors().line),
                    shape.round * u);
  }
  ImGui::PushID(id.c_str());
  const ImGuiID group = ImGui::GetID("##lit");
  bool changed = false;
  struct Part {
    ImRect box;
    bool hovered = false;
  };
  std::array<Part, kMostSegments> placed{};
  ImGui::SetCursorScreenPos(at);
  ImGui::BeginGroup();
  float x = at.x + shape.pad * u;
  // One control, one stop of the Tab key: the current choice, and the arrows go to the others.
  const std::size_t stop = tab_stop(choices, chosen);
  for (std::size_t i = 0; i < choices.size(); ++i) {
    ImGui::SetCursorScreenPos({x, at.y});
    ImGui::BeginDisabled(!choices[i].offered);
    ImGui::PushItemFlag(ImGuiItemFlags_NoTabStop, i != stop);
    if (ImGui::InvisibleButton(choices[i].name, {std::max(widths[i], 1.0F), height},
                               ImGuiButtonFlags_EnableNav) &&
        static_cast<int>(i) != chosen) {
      chosen = static_cast<int>(i);
      changed = true;
    }
    ImGui::PopItemFlag();
    ImGui::EndDisabled();
    placed[i] = {.box = {{x, at.y + shape.pad * u}, {x + widths[i], at.y + height - shape.pad * u}},
                 .hovered = ImGui::IsItemHovered()};
    x += widths[i] + shape.gap * u;
  }
  if (track && chosen >= 0) {
    const ImRect& current = placed[static_cast<std::size_t>(chosen)].box;
    // Relative to the control: a page that scrolls or slides does not set it moving.
    const Lit where = slide(group, {.left = current.Min.x - at.x, .right = current.Max.x - at.x});
    list->AddRectFilled({at.x + where.left, current.Min.y}, {at.x + where.right, current.Max.y},
                        ImGui::GetColorU32(lit), shape.part * u);
    if (shape.underline) {
      const float middle = at.x + (where.left + where.right) * 0.5F;
      list->AddRectFilled({middle - 8.0F * u, current.Max.y - 3.0F * u}, {middle + 8.0F * u, current.Max.y},
                          ImGui::GetColorU32(off ? theme::colors().text_disabled : theme::accent()),
                          1.5F * u);
    }
  }
  for (std::size_t i = 0; i < choices.size(); ++i) {
    const bool on = static_cast<int>(i) == chosen;
    const ImRect& box = placed[i].box;
    if (!track)
      draw_lone_part(list, box, on, i == 0, i + 1 == choices.size(),
                     ImGui::GetColorU32(on    ? lit
                                        : off ? theme::colors().raised
                                              : shape.rest));
    if (placed[i].hovered && !on)
      list->AddRectFilled(box.Min, box.Max, ImGui::GetColorU32(ImVec4(1.0F, 1.0F, 1.0F, 0.07F)),
                          shape.part * u);
    draw_name(choices[i], box, on, off);
  }
  ImGui::EndGroup();
  ImGui::PopID();
  return changed;
}

bool labelled_segments(const char* label, Spot spot, int& chosen, std::span<const Choice> choices,
                       bool modified) {
  // In a row, as wide as equal buttons ask, within the share of the row a field may take.
  float width = segments_least(choices);
  if (rows_open() && spot == Spot::Beside)
    width = std::max(width, std::min(even_width(choices), row_width() * kRowShare));
  const std::string id = field_at(label, spot, width, modified);
  return segments(id, chosen, choices, field_room(), !rows_open() || spot == Spot::Under);
}

// --- Swatches ---

int swatches(const char* label, std::span<const ImVec4> colors, int chosen, bool more, const char* said,
             bool modified) {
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
    ImGui::PushItemFlag(ImGuiItemFlags_NoTabStop, i != static_cast<std::size_t>(std::max(chosen, 0)));
    if (ImGui::InvisibleButton("##swatch", {kSwatch * u, tall}, ImGuiButtonFlags_EnableNav))
      pressed = static_cast<int>(i);
    ImGui::PopItemFlag();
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
