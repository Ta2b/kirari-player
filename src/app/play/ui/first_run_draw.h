// The drawing shared by the first-launch assistant's screens (first_run_wizard.cpp, wizard_screens.cpp):
// notes, section titles, accent colour.
#pragma once

#include <string>

#include <imgui.h>

#include "app/play/ui/first_run.h"
#include "app/play/ui/theme.h"

namespace kirari::app::play {

void note(const std::string& text);  // greyed text, wrapped to the width
void section(const char* title);     // title in accent colour, underlined
// A screen's main button, in the accent colour; its hover stays light, the common dark hover dimmed its dark
// text.
bool accent_button(const char* label, float tall);

}  // namespace kirari::app::play
