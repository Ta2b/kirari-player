// The cross that closes the settings panel. ImGui's, on hover, put a small blue square with sharp corners
// stuck to the cross; this one takes the hover of the bar's round buttons: a centred light disc.
#pragma once

namespace kirari::app::play::panel {

// Right after ImGui::Begin of a window opened without p_open: draws the cross in place of ImGui's, in the
// title bar, and returns true on click.
bool close_button();

}  // namespace kirari::app::play::panel
