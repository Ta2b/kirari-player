// The theme's panes (theme.h, Pane) behind what the interface draws: a panel of the playback bar, a window,
// and every list, menu and tooltip of a frame at once.
#pragma once

#include <imgui.h>

#include "app/play/ui/glass_shape.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play {

// The pane between min and max, in pixels, with corners of `round` pixels.
GlassShape pane_shape(const theme::Pane& pane, ImVec2 min, ImVec2 max, float round, float opacity);
// Draws the pane in `list`, with its edge.
void draw_pane(ImDrawList* list, const theme::Pane& pane, ImVec2 min, ImVec2 max, float round, float opacity);
// The settings window's pane, under what it has drawn: between Begin and End.
void back_window(float opacity);
// The panes of the other windows of the frame, lists, menus and tooltips among them, before ImGui::Render.
void back_windows();

}  // namespace kirari::app::play
