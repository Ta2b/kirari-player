// The settings panel's Audio tab (settings_sound.cpp).
#pragma once

#include <string>
#include <string_view>

#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_panel.h"

namespace kirari::app::play {

// True while the audio delay slider is held.
bool sound_tab(PlaySettings& d, const SettingsChoices& choices);
// Another device chosen (audio_device different from before): the previous one's delay is kept for it, the
// new one's taken back, 0 if it has none. system_default: the card the system takes; following it or naming
// it is the same device, the delay stays.
void switch_device_delay(PlaySettings& d, const std::string& before, std::string_view system_default = {});

}  // namespace kirari::app::play
