// Video > General > Calibration: this display's calibration profile (bench/calibration_offer.h), whether Auto
// follows it and why not, "Calibrate now", "Copy the results", and "Back to the calibrated profile" when the
// user's own settings play. Under Advanced, the trials the profile was measured from, each with Apply. The
// profile lives in calibration-<display>.toml, next to play.toml.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "app/play/bench/machine_calibration.h"
#include "app/play/session/input.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_panel.h"

namespace kirari::app::play {

struct CalibrationNote {
  // The display the profile was read for (display_key); empty: to read again (the page opens, a measure). The
  // window can change screen with the menu open.
  std::string read_for;
  std::optional<MachineCalibration> profile;  // this display's
  bool on_battery = false;                    // read again every few seconds, not at each frame
  std::int64_t battery_read_us = 0;
  bool copied = false;  // "Copy the results" pressed since the profile was read
};

// The profile of the menu's screen and the battery into note, each read again only when it is due.
void read_profile(const SettingsChoices& choices, CalibrationNote& calibration);

// The Calibration box. "Calibrate now" goes into actions (calibration_screen.h runs it); "Back to the
// calibrated profile" changes d and returns true: it applies at once, without "Apply".
bool calibration_section(PlaySettings& d, const SettingsChoices& choices, CalibrationNote& note,
                         std::vector<Input>& actions);

// Advanced: the profile's trials, coloured by their margin; a row's Apply plays its chain in Custom and
// returns true.
bool calibration_trials(PlaySettings& d, const SettingsChoices& choices, CalibrationNote& note);

}  // namespace kirari::app::play
