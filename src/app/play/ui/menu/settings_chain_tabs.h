// The Video > Upscaling (SPAN, reduction, sharpness) and Video > Interpolation tabs of the settings menu,
// which set the chain: playback shows them, and the Export tab (settings_export.h) takes them back for the
// export's chain. Each tab has its common part and its advanced part, drawn under "Advanced".
#pragma once

#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_panel.h"
#include "chain/plan/precision.h"

namespace kirari::app::play {

void image_tab(PlaySettings& d, const SettingsChoices& choices);
// The reduction filter and SPAN's precision.
void upscale_advanced(PlaySettings& d, const SettingsChoices& choices);
// exporting: an export's chain, without what only applies on screen (screen and live limits).
void fluidity_tab(PlaySettings& d, const SettingsChoices& choices, bool exporting = false);
// GMFSS and the trials.
void motion_advanced(PlaySettings& d, const SettingsChoices& choices, bool exporting = false);
// A network's precision notch, among those this machine provides; nothing when Balanced is the only one. True
// if the choice changed.
bool precision_combo(const char* title, PrecisionTier& tier, const TierSupport& support);

}  // namespace kirari::app::play
