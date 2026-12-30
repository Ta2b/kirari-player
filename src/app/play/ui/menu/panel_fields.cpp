// The fields of the menu in the shapes of the theme (panel_fields.h).
#include "app/play/ui/menu/panel_fields.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>
#include <unordered_map>

#include <imgui.h>
#include <imgui_internal.h>

#include "app/play/ui/ellipsis.h"
#include "app/play/ui/menu/panel_rows.h"
#include "app/play/ui/motion.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/theme_icons.h"

namespace kirari::app::play::panel {
namespace {

bool greyed() {
  return (ImGui::GetCurrentContext()->CurrentItemFlags & ImGuiItemFlags_Disabled) != 0;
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

bool parts(const std::string& id, int& chosen, std::span<const Choice> choices, float room, bool whole) {
  const theme::SegmentShape& shape = theme::look().segments;
  const float u = theme::unit();
  ImDrawList* list = ImGui::GetWindowDrawList();
  const float height = ImGui::GetFrameHeight();
  const auto wide_of = [](const Choice& choice) {
    return name_width(choice) + 2.0F * ImGui::GetStyle().FramePadding.x;
  };
  float natural = 2.0F * shape.pad * u + shape.gap * u * static_cast<float>(choices.size() - 1);
  for (const Choice& choice : choices) natural += wide_of(choice);
  // Each part gives a share of what is missing when the names are too long for their margins.
  const float extra = natural > room || whole ? (room - natural) / static_cast<float>(choices.size()) : 0.0F;
  ImVec2 at = ImGui::GetCursorScreenPos();
  const float width = whole ? room : std::min(natural, room);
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
  const std::size_t count = std::min(choices.size(), placed.size());
  ImGui::SetCursorScreenPos(at);
  ImGui::BeginGroup();
  float x = at.x + shape.pad * u;
  for (std::size_t i = 0; i < count; ++i) {
    const float wide = wide_of(choices[i]) + extra;
    ImGui::SetCursorScreenPos({x, at.y});
    ImGui::BeginDisabled(!choices[i].offered);
    if (ImGui::InvisibleButton(choices[i].name, {std::max(wide, 1.0F), height}) &&
        static_cast<int>(i) != chosen) {
      chosen = static_cast<int>(i);
      changed = true;
    }
    ImGui::EndDisabled();
    placed[i] = {.box = {{x, at.y + shape.pad * u}, {x + wide, at.y + height - shape.pad * u}},
                 .hovered = ImGui::IsItemHovered()};
    x += wide + shape.gap * u;
  }
  const ImRect current =
      placed[static_cast<std::size_t>(std::clamp(chosen, 0, static_cast<int>(count) - 1))].box;
  if (track) {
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
  for (std::size_t i = 0; i < count; ++i) {
    const bool on = static_cast<int>(i) == chosen;
    const ImRect& box = placed[i].box;
    if (!track)
      draw_lone_part(list, box, on, i == 0, i + 1 == count, ImGui::GetColorU32(on ? lit : shape.rest));
    if (placed[i].hovered && !on)
      list->AddRectFilled(box.Min, box.Max, ImGui::GetColorU32(ImVec4(1.0F, 1.0F, 1.0F, 0.07F)),
                          shape.part * u);
    const char* const name = choices[i].name;
    const ImVec2 text = ImGui::CalcTextSize(name, nullptr, true);
    const float whole_name = name_width(choices[i]);
    const ImVec4 ink = !choices[i].offered ? theme::colors().text_disabled
                       : on && !off        ? shape.on_lit
                                           : theme::colors().text;
    list->AddText(
        {std::round(box.GetCenter().x - whole_name * 0.5F), std::round(box.GetCenter().y - text.y * 0.5F)},
        ImGui::GetColorU32(ink), name, ImGui::FindRenderedTextEnd(name));
    ImGui::LogText(" %.*s", static_cast<int>(ImGui::FindRenderedTextEnd(name) - name), name);
    if (choices[i].advised)
      advised_star(box.GetCenter().x + whole_name * 0.5F, box.GetCenter().y, on ? ink : theme::colors().good);
  }
  ImGui::EndGroup();
  ImGui::PopID();
  return changed;
}

namespace {

// Material 3's: a thick rail cut on both sides of an upright handle, a dot where it ends.
void draw_cut_slider(float left, float right, ImVec2 at, ImVec4 accent) {
  const theme::SliderShape& shape = theme::look().slider;
  const float u = theme::unit();
  ImDrawList* list = ImGui::GetWindowDrawList();
  const float half = shape.rail * u * 0.5F;
  const float cut = (shape.knob_gap + shape.knob_width * 0.5F) * u;
  const auto part = [&](float from, float to, ImVec4 color, bool first) {
    if (to - from < 1.0F) return;
    const ImVec2 min{from, at.y - half};
    const ImVec2 max{to, at.y + half};
    const float outer = std::min(half, (to - from) * 0.5F);
    const float inner = std::min(2.0F * u, outer);
    const float middle = std::floor((from + to) * 0.5F);
    list->AddRectFilled(min, {middle, max.y}, ImGui::GetColorU32(color), first ? outer : inner,
                        ImDrawFlags_RoundCornersLeft);
    list->AddRectFilled({middle, min.y}, max, ImGui::GetColorU32(color), first ? inner : outer,
                        ImDrawFlags_RoundCornersRight);
  };
  part(left, at.x - cut, accent, true);
  part(at.x + cut, right, theme::colors().rail, false);
  if (right - half > at.x + cut + 2.0F * u)
    list->AddCircleFilled({right - half, at.y}, 2.0F * u, ImGui::GetColorU32(accent));
  const float wide = shape.knob_width * u * 0.5F;
  list->AddRectFilled({at.x - wide, at.y - shape.knob * u * 0.5F},
                      {at.x + wide, at.y + shape.knob * u * 0.5F}, ImGui::GetColorU32(accent), wide);
}

}  // namespace

void draw_slider(ImVec2 rail_min, ImVec2 rail_max, float ratio, float grab, bool hovered, bool held) {
  const theme::SliderShape& shape = theme::look().slider;
  const float u = theme::unit();
  const bool off = greyed();
  const ImVec4 accent = off             ? theme::colors().text_disabled
                        : shape.neutral ? theme::colors().text
                                        : theme::accent();
  ImDrawList* list = ImGui::GetWindowDrawList();
  const float middle = std::round((rail_min.y + rail_max.y) * 0.5F);
  const float half = shape.rail * u * 0.5F;
  const float x = rail_min.x + grab * 0.5F + (rail_max.x - rail_min.x - grab) * std::clamp(ratio, 0.0F, 1.0F);
  if (shape.knob_gap > 0.0F) return draw_cut_slider(rail_min.x, rail_max.x, {x, middle}, accent);
  list->AddRectFilled({rail_min.x, middle - half}, {rail_max.x, middle + half},
                      ImGui::GetColorU32(theme::colors().rail), half);
  if (shape.filled && x > rail_min.x + half * 2.0F)
    list->AddRectFilled({rail_min.x, middle - half}, {x, middle + half}, ImGui::GetColorU32(accent), half);
  const float grown = held ? 0.96F : hovered ? 1.08F : 1.0F;
  const float radius = shape.knob * u * 0.5F * (shape.inner > 0.0F ? 1.0F : grown);
  if (shape.knob_width > 0.0F) {
    const float wide = shape.knob_width * u * 0.5F * grown;
    list->AddRectFilled({x - wide - 0.5F * u, middle - radius}, {x + wide + 0.5F * u, middle + radius + u},
                        ImGui::GetColorU32({0, 0, 0, 0.30F}), radius);
    list->AddRectFilled({x - wide, middle - radius}, {x + wide, middle + radius},
                        ImGui::GetColorU32(shape.knob_color), radius);
    return;
  }
  if (!shape.accented)
    list->AddCircleFilled({x, middle + 0.5F * u}, radius + 0.5F * u, ImGui::GetColorU32({0, 0, 0, 0.30F}));
  list->AddCircleFilled({x, middle}, radius, ImGui::GetColorU32(shape.accented ? accent : shape.knob_color));
  if (shape.edge > 0.0F)
    list->AddCircle({x, middle}, radius - shape.edge * u * 0.5F,
                    ImGui::GetColorU32(hovered || held ? accent : shape.knob_edge), 0, shape.edge * u);
  if (shape.inner > 0.0F) {
    const float dot = held ? 0.84F : hovered ? 1.18F : 1.0F;
    list->AddCircleFilled({x, middle}, shape.inner * u * 0.5F * dot, ImGui::GetColorU32(accent));
  }
}

bool themed_combo(const char* id, const std::string& preview, ImGuiComboFlags flags) {
  const theme::Look& look = theme::look();
  const float u = theme::unit();
  const ImGuiStyle& style = ImGui::GetStyle();
  const float sign = look.updown ? 12.0F * u : 16.0F * u;
  const float around = 2.0F * style.FramePadding.x + sign + 6.0F * u;
  ImGuiWindow* window = ImGui::GetCurrentWindow();
  float width = ImGui::CalcItemWidth();
  if (rows_open() && ImGui::GetCurrentTable() == nullptr) {  // in a table, it fills its cell
    const float room = std::max(ImGui::GetContentRegionAvail().x, 1.0F);
    width = std::min(std::max(ImGui::CalcTextSize(preview.c_str()).x + around, look.list_least * u), room);
    ImGui::SetCursorScreenPos({window->DC.CursorPos.x + room - width, window->DC.CursorPos.y});
  }
  const std::string shown = ellipsize(preview, width - around);
  const ImVec2 at = window->DC.CursorPos;
  ImGui::SetNextItemWidth(width);
  if (look.flat_lists) {
    ImGui::PushStyleColor(ImGuiCol_FrameBg, theme::with_alpha(theme::colors().raised, 0.0F));
    ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, theme::colors().raised);
  }
  const bool open = ImGui::BeginCombo(id, shown.c_str(), flags | ImGuiComboFlags_NoArrowButton);
  if (look.flat_lists) ImGui::PopStyleColor(2);
  draw_icon(window->DrawList, look.updown ? Icon::UpDown : Icon::Down,
            {at.x + width - style.FramePadding.x - sign * 0.5F, at.y + ImGui::GetFrameHeight() * 0.5F}, sign,
            ImGui::GetColorU32(theme::colors().text_secondary));
  return open;
}

}  // namespace kirari::app::play::panel
