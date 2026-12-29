// The fields of the menu in the shapes of the theme (theme::Look): the parts of a choice, the rail and the
// knob of a slider, a list with its chevron. Classic keeps its own (panel_controls.h, panel_style.h).
#pragma once

#include <span>
#include <string>

#include <imgui.h>

namespace kirari::app::play::panel {

// The width the parts of a choice need, each as wide as its name.
float parts_width(std::span<const char* const> names);

// Two or three choices in one control, against the right edge of the field. True if the choice changed.
bool parts(const std::string& id, int& chosen, std::span<const char* const> names, bool whole = false);

// The rail of a slider and its knob, over the last item. ratio: the value, from 0 to 1; grab: the width of
// ImGui's own grab, half of which the knob keeps from each end.
void draw_slider(ImVec2 rail_min, ImVec2 rail_max, float ratio, float grab, bool hovered, bool held);

// A list as BeginCombo opens it, as wide as its current choice in a row. Closed by ImGui::EndCombo.
bool themed_combo(const char* id, const std::string& preview, ImGuiComboFlags flags);

}  // namespace kirari::app::play::panel
