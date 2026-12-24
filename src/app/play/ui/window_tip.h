// The tooltips outside the menu (panel_tip.h has the menu's): a text wider than the window wraps, ImGui's own
// went past its edge.
#pragma once

#include <string_view>

namespace kirari::app::play {

// The gap a tooltip keeps from the window's sides, in pixels.
float tip_margin();
// The widest a tooltip's text can be, in pixels.
float tip_room();
// The tooltip of the last item, for whoever tested the hover; its place is the next window's.
void draw_tip(std::string_view text);

}  // namespace kirari::app::play
