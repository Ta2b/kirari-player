// The hover that spreads: when the pointer enters a button, a checkbox, a list or a tab, its hover colour
// starts from the entry point and covers the whole control in a growing circle (Material Design's "ink",
// without the ripple on click). ImGui only draws the hover as a flat fill, all at once; its hover colours
// therefore receive a mark (one bit of difference, invisible) that lets us find, after drawing, the hovered
// control's background in its window's list. This background takes back its rest colour, and the circle,
// clipped to its shape, slips in right after it: under the text, the tick and the border.
#pragma once

#include <cstdint>

#include <imgui.h>

namespace kirari::app::play {

// At the end of the theme: marks the hover colours of buttons, fields, lists and tabs.
void mark_hover_colors(ImGuiStyle& style);

// A hover colour pushed by a control (PushStyleColor(ImGuiCol_ButtonHovered, inked(…))): it spreads too. Its
// rest colour is read in the previous frame.
ImVec4 inked(ImVec4 hovered);

// Before ImGui::Render: grows the hover of the control under the pointer.
void spread_hover_ink(std::int64_t now_us);

}  // namespace kirari::app::play
