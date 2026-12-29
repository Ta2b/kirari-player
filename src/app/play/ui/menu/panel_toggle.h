// The on/off control of the themes that do not draw a checkbox (theme::Toggle): a switch in the shape of its
// design system, or a dot.
#pragma once

#include <imgui.h>

namespace kirari::app::play::panel {

ImVec2 toggle_size();

// The control at `at`, for the item `id`: its knob slides when the value changes. Greyed with the item.
void draw_toggle(ImDrawList* list, ImVec2 at, ImGuiID id, bool on, bool hovered);

// A switch and its text after it, where a checkbox would be. True if it was toggled.
bool toggle(const char* label, bool& value);

}  // namespace kirari::app::play::panel
