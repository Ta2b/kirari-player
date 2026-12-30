// The fields of the menu in the shapes of the theme (theme::Look): the parts of a choice, the rail and the
// knob of a slider, a list with its chevron. Classic keeps its own (panel_controls.h, panel_style.h).
#pragma once

#include <span>
#include <string>

#include <imgui.h>

#include "app/play/ui/menu/panel_choice.h"

namespace kirari::app::play::panel {

// The choices of a setting in one control, over room pixels: each part as wide as its name, against the right
// edge of the field, or over the whole width. True if the choice changed.
bool parts(const std::string& id, int& chosen, std::span<const Choice> choices, float room, bool whole);

// The rail of a slider and its knob, over the last item. ratio: the value, from 0 to 1; grab: the width of
// ImGui's own grab, half of which the knob keeps from each end.
void draw_slider(ImVec2 rail_min, ImVec2 rail_max, float ratio, float grab, bool hovered, bool held);

// A list as BeginCombo opens it, as wide as its current choice in a row. Closed by ImGui::EndCombo.
bool themed_combo(const char* id, const std::string& preview, ImGuiComboFlags flags);

}  // namespace kirari::app::play::panel
