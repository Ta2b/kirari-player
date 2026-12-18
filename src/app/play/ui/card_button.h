// The button of the cards put over the video ("Next episode", a folder's series): filled and bright for the
// main action, dark for the other.
#pragma once

namespace kirari::app::play {

// True if it has just been pressed. width in pixels, the height that of a line.
bool card_button(const char* label, float width, bool primary);

}  // namespace kirari::app::play
