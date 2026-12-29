// The menu of the picture enhancements, opened from the playback bar: what the chain does to this video, each
// stage with its switch, the saturation and the preset. A change goes through as in the settings: live, or by
// reloading the video at the same place.
#pragma once

#include <string>

#include "app/play/ui/overlay/overlay.h"

namespace kirari::app::play::overlay {

inline constexpr const char* kPictureMenu = "##picture_menu";

// "4K · 144 fps": what the chain makes of this video. whole: "1080p → 4K · 144 fps".
std::string picture_text(const Overlay& o, bool whole);

// Draws the menu when its popup is open, its right edge on `right`, above `edge`, or under it at the top of
// the window.
void picture_menu(Overlay& o, float right, float edge);

}  // namespace kirari::app::play::overlay
