// The fields of the menu in the shapes of the theme (theme::Look): the rail and the knob of a slider, a list
// with its chevron. Classic keeps its own (panel_style.h); the buttons of a choice are in panel_choice.h.
#pragma once

#include <string>

#include <imgui.h>

namespace kirari::app::play::panel {

// The rail of a slider and its knob, over the last item. ratio: the value, from 0 to 1; grab: the width of
// ImGui's own grab, half of which the knob keeps from each end.
void draw_slider(ImVec2 rail_min, ImVec2 rail_max, float ratio, float grab, bool hovered, bool held);

// The width a list needs to show this choice whole.
float list_width(const char* preview);

// A list that fits in the window shows whole: nothing says that its last names are under a scroll.
constexpr ImGuiComboFlags whole_list(ImGuiComboFlags flags) {
  return (flags & ImGuiComboFlags_HeightMask_) == 0 ? flags | ImGuiComboFlags_HeightLarge : flags;
}

// A list as BeginCombo opens it, as wide as its current choice in a row. Closed by ImGui::EndCombo.
bool themed_combo(const char* id, const std::string& preview, ImGuiComboFlags flags = 0);

}  // namespace kirari::app::play::panel
