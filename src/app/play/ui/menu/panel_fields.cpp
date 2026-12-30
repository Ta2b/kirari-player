// The fields of the menu in the shapes of the theme (panel_fields.h).
#include "app/play/ui/menu/panel_fields.h"

#include <algorithm>
#include <cmath>
#include <string>

#include <imgui.h>
#include <imgui_internal.h>

#include "app/play/ui/ellipsis.h"
#include "app/play/ui/menu/panel_rows.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/theme_icons.h"

namespace kirari::app::play::panel {
namespace {

bool greyed() {
  return (ImGui::GetCurrentContext()->CurrentItemFlags & ImGuiItemFlags_Disabled) != 0;
}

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

namespace {

float list_sign() {
  return (theme::look().updown ? 12.0F : 16.0F) * theme::unit();
}

float around_list() {
  return 2.0F * ImGui::GetStyle().FramePadding.x + list_sign() + 6.0F * theme::unit();
}

}  // namespace

float list_width(const char* preview) {
  return std::ceil(ImGui::CalcTextSize(preview, nullptr, true).x + around_list());
}

bool themed_combo(const char* id, const std::string& preview, ImGuiComboFlags flags) {
  const theme::Look& look = theme::look();
  const float u = theme::unit();
  const ImGuiStyle& style = ImGui::GetStyle();
  const float sign = list_sign();
  const float around = around_list();
  ImGuiWindow* window = ImGui::GetCurrentWindow();
  float width = ImGui::CalcItemWidth();
  if (rows_open() && ImGui::GetCurrentTable() == nullptr) {  // in a table, it fills its cell
    const float room = std::max(ImGui::GetContentRegionAvail().x, 1.0F);
    width = std::min(std::max(list_width(preview.c_str()), look.list_least * u), room);
    // Without a frame at rest, it is its sign that ends where the other controls do.
    const float past = look.flat_lists ? std::min(style.FramePadding.x, (look.row_pad - 2.0F) * u) : 0.0F;
    ImGui::SetCursorScreenPos({window->DC.CursorPos.x + room - width + past, window->DC.CursorPos.y});
  }
  const std::string shown = ellipsize(preview, width - around);
  const ImVec2 at = window->DC.CursorPos;
  ImGui::SetNextItemWidth(width);
  if (look.flat_lists) {
    ImGui::PushStyleColor(ImGuiCol_FrameBg, theme::with_alpha(theme::colors().raised, 0.0F));
    ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, theme::colors().raised);
  }
  // The entries bring most of their own space.
  ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(style.WindowPadding.x, 6.0F * u));
  flags = whole_list(flags);
  const bool open = ImGui::BeginCombo(id, shown.c_str(), flags | ImGuiComboFlags_NoArrowButton);
  ImGui::PopStyleVar();
  if (look.flat_lists) ImGui::PopStyleColor(2);
  draw_icon(window->DrawList, look.updown ? Icon::UpDown : Icon::Down,
            {at.x + width - style.FramePadding.x - sign * 0.5F, at.y + ImGui::GetFrameHeight() * 0.5F}, sign,
            ImGui::GetColorU32(theme::colors().text_secondary));
  return open;
}

}  // namespace kirari::app::play::panel
