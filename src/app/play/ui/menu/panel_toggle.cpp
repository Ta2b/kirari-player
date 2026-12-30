// The switches of the themes (panel_toggle.h).
#include "app/play/ui/menu/panel_toggle.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include <imgui.h>
#include <imgui_internal.h>

#include "app/play/ui/motion.h"
#include "app/play/ui/theme.h"
#include "app/play/ui/theme_icons.h"

namespace kirari::app::play::panel {
namespace {

// How far each switch on screen is from off (0) to on (1).
float slid(ImGuiID id, bool on) {
  static std::unordered_map<ImGuiID, float> known;
  const auto [at, fresh] = known.try_emplace(id, on ? 1.0F : 0.0F);
  if (!fresh) at->second = approach(at->second, on ? 1.0F : 0.0F, ImGui::GetIO().DeltaTime, 22.0F);
  return at->second;
}

void draw_dot(ImDrawList* list, ImVec2 at, bool on, ImU32 color) {
  const float u = theme::unit();
  const ImVec2 size = toggle_size();
  const ImVec2 middle{at.x + size.x * 0.5F, at.y + size.y * 0.5F};
  list->AddCircle(middle, 5.0F * u, color, 0, 1.5F * u);
  if (on) list->AddCircleFilled(middle, 3.0F * u, color);
}

// Classic's: a square with the tick in the accent, which draws itself from its short arm.
void draw_box(ImDrawList* list, ImVec2 at, float t, bool greyed, bool hovered) {
  const float u = theme::unit();
  const float side = toggle_size().x;
  const theme::Palette& c = theme::colors();
  list->AddRectFilled(at, {at.x + side, at.y + side},
                      ImGui::GetColorU32(hovered && !greyed ? c.raised_active : c.raised), 6.0F * u);
  if (t <= 0.02F) return;
  const auto point = [&](float x, float y) { return ImVec2(at.x + side * x, at.y + side * y); };
  const ImVec2 start = point(0.24F, 0.53F);
  const ImVec2 bend = point(0.42F, 0.71F);
  const ImVec2 tip = point(0.77F, 0.31F);
  const auto between = [](ImVec2 a, ImVec2 b, float s) {
    return ImVec2(a.x + (b.x - a.x) * s, a.y + (b.y - a.y) * s);
  };
  list->PathLineTo(start);
  list->PathLineTo(between(start, bend, std::min(t * 3.0F, 1.0F)));
  if (t > 1.0F / 3.0F) list->PathLineTo(between(bend, tip, (t * 3.0F - 1.0F) * 0.5F));
  list->PathStroke(ImGui::GetColorU32(greyed ? c.text_disabled : theme::accent()), 2.6F * u);
}

}  // namespace

ImVec2 toggle_size() {
  const float u = theme::unit();
  if (theme::look().toggle == theme::Toggle::Box) return {22.0F * u, 22.0F * u};
  if (theme::look().toggle != theme::Toggle::Switch) return {14.0F * u, 14.0F * u};
  return {theme::look().knob.width * u, theme::look().knob.height * u};
}

void draw_toggle(ImDrawList* list, ImVec2 at, ImGuiID id, bool on, bool hovered) {
  const theme::Look& look = theme::look();
  const bool greyed = (ImGui::GetCurrentContext()->LastItemData.ItemFlags & ImGuiItemFlags_Disabled) != 0;
  if (look.toggle == theme::Toggle::Box) return draw_box(list, at, slid(id, on), greyed, hovered);
  if (look.toggle != theme::Toggle::Switch) return draw_dot(list, at, on, ImGui::GetColorU32(ImGuiCol_Text));
  const theme::SwitchShape& shape = look.knob;
  const float u = theme::unit();
  const float t = slid(id, on);
  const ImVec4 lit = greyed          ? theme::colors().text_disabled
                     : shape.neutral ? theme::colors().text
                                     : theme::accent();
  const ImVec2 size{shape.width * u, shape.height * u};
  const ImVec2 end{at.x + size.x, at.y + size.y};
  list->AddRectFilled(at, end, ImGui::GetColorU32(theme::mix(shape.track, lit, t)), size.y * 0.5F);
  if (shape.border > 0.0F) {
    const float half = shape.border * u * 0.5F;
    list->AddRect({at.x + half, at.y + half}, {end.x - half, end.y - half},
                  ImGui::GetColorU32(theme::mix(shape.edge, lit, t)), size.y * 0.5F - half, ImDrawFlags_None,
                  shape.border * u);
  }
  // The knob keeps the same margin at both ends, whatever its size on each side.
  const float tall = (shape.knob_off + (shape.knob_on - shape.knob_off) * t) * u * (hovered ? 1.06F : 1.0F);
  const float wide = shape.knob_width > 0.0F ? shape.knob_width * u : tall;
  const float from = at.x + size.y * 0.5F + (shape.knob_width > 0.0F ? (wide - tall) * 0.5F : 0.0F);
  const float to = end.x - size.y * 0.5F - (shape.knob_width > 0.0F ? (wide - tall) * 0.5F : 0.0F);
  const ImVec2 middle{from + (to - from) * t, at.y + size.y * 0.5F};
  list->AddRectFilled({middle.x - wide * 0.5F, middle.y - tall * 0.5F},
                      {middle.x + wide * 0.5F, middle.y + tall * 0.5F},
                      ImGui::GetColorU32(theme::mix(shape.knob, shape.knob_lit, t)), tall * 0.5F);
  if (shape.ring.w > 0.0F)
    list->AddCircle(middle, tall * 0.5F - 0.75F * u, ImGui::GetColorU32(shape.ring), 0, 1.5F * u);
  if (shape.check && t > 0.5F)
    draw_icon(list, Icon::Check, middle, 16.0F * u,
              ImGui::GetColorU32(theme::with_alpha(theme::accent(), (t - 0.5F) * 2.0F)));
}

bool toggle(const char* label, bool& value) {
  const ImVec2 at = ImGui::GetCursorScreenPos();
  const ImVec2 size = toggle_size();
  const float gap = ImGui::GetStyle().ItemInnerSpacing.x +
                    (theme::look().toggle == theme::Toggle::Box ? 2.0F * theme::unit() : 0.0F);
  const char* end = ImGui::FindRenderedTextEnd(label);
  const ImVec2 text = ImGui::CalcTextSize(label, end);
  const float tall = std::max(text.y, ImGui::GetFrameHeight());
  const bool pressed = ImGui::InvisibleButton(label, {size.x + (end == label ? 0.0F : gap + text.x), tall},
                                              ImGuiButtonFlags_EnableNav);
  if (pressed) {
    value = !value;
    ImGui::MarkItemEdited(ImGui::GetItemID());
  }
  draw_toggle(ImGui::GetWindowDrawList(), {at.x, at.y + std::floor((tall - size.y) * 0.5F)},
              ImGui::GetItemID(), value, ImGui::IsItemHovered());
  ImGui::RenderText({at.x + size.x + gap, at.y + std::floor((tall - text.y) * 0.5F)}, label, end);
  return pressed;
}

}  // namespace kirari::app::play::panel
