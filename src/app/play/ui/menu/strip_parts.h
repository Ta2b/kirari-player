// What the strips around the settings share (settings_layout.cpp, settings_strips.cpp): their buttons, the
// font of their titles, and the empty part that moves the window.
#pragma once

#include <string>

#include <imgui.h>

#include "app/play/ui/theme_icons.h"

namespace kirari::app::play::panel {

// A button with only an icon; its text comes under the pointer. The last item is the button.
// rest: its background away from the pointer.
bool icon_button(const char* id, Icon icon, ImVec2 centre, float side, const char* text, ImU32 rest = 0);

// The font of a title, `size` times the interface's.
class TitleFont {
 public:
  explicit TitleFont(float size, bool strong = true);
  ~TitleFont() { ImGui::PopFont(); }
  TitleFont(const TitleFont&) = delete;
  TitleFont& operator=(const TitleFont&) = delete;
};

// An empty strip that moves the window, in place of ImGui's title bar.
void drag_strip(const char* id, ImVec2 min, ImVec2 max);

}  // namespace kirari::app::play::panel
