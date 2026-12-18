// The motion of a whole ImGui window, after it is drawn: grown from a point, or shifted, without changing its
// layout (ImGui can neither grow nor shift a window without laying it out again, which would make its scroll
// bars jump). The vertices and clip rectangles already drawn for the window and its children are transformed:
// p' = pivot + (p − pivot) × scale + offset. The pointer, for its part, targets the final place: the
// transformation only lasts one animation.
#pragma once

#include <imgui.h>

struct ImGuiWindow;

namespace kirari::app::play {

// To call after root's End (or EndChild), before ImGui::Render.
void transform_window(const ImGuiWindow* root, ImVec2 pivot, float scale, ImVec2 offset);

}  // namespace kirari::app::play
