// The short tooltips, a name or a sentence (panel_tip.h has those of the settings): a text wider than the
// window wraps, ImGui's own went past its edge.
#pragma once

#include <string_view>

#include <imgui.h>

namespace kirari::app::play {

// The gap a tooltip keeps from the window's sides, in pixels.
float tip_margin();
// The widest a tooltip's text can be, in pixels.
float tip_room();
// The tooltip of the last item, for whoever tested the hover; its place is the next window's.
void draw_tip(std::string_view text);
// Places the next tooltip above the last item, centred, as on YouTube: under the pointer, where ImGui puts
// them, the bottom of the screen pushed them back onto the icon, which they half covered. Near an edge, the
// tooltip aligns with the item; a long one (the next episode's title) then stays inside the window, which
// ImGui does not see to when the place is given. An item at the top of the window has it below.
void place_tip_beside(ImVec2 text);
// The tooltip of the last item, there.
void draw_tip_beside(std::string_view text);

}  // namespace kirari::app::play
