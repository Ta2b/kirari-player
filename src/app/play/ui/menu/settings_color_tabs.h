// The colours and HDR of the settings menu: the output of Video > General, and the Video > Image tab (anime
// grade colours, in HDR as in SDR; screen peak, surface white, flashes; in Advanced, the LUTs and the grade
// computation).
#pragma once

#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_panel.h"
#include "core/profile.h"

namespace kirari::app::play {

// A slider on a grade setting (double); true if it moved. The value comes back rounded to the hundredth and
// bounded.
bool grade_slider(const char* label, double& value, core::Range<double> range);
// Video > General: the wanted HDR output (Auto, On, Off) and what is running.
void output_section(PlaySettings& d, const SettingsChoices& choices);
// What "Display peak" says of its unit, which only KDE changes (SettingsChoices::kde_session).
const char* display_peak_tip(bool kde_session);
// Video > Image: colours, HDR brightness, and in Advanced the LUTs and the grade.
void image_page(PlaySettings& d, const SettingsChoices& choices);

}  // namespace kirari::app::play
