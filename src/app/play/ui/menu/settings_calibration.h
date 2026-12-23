// Video > General > Calibration: this display's calibration profile (bench/calibration_offer.h), whether Auto
// follows it and why not, "Calibrate now", "Copy the results", and "Back to the calibrated profile" when the
// user's own settings play. Under Advanced, the trials the profile was measured from, each with Apply. The
// profile lives in calibration-<display>.toml, next to play.toml.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "app/play/bench/machine_calibration.h"
#include "app/play/session/input.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/menu/settings_panel.h"

namespace kirari::app::play {

// What the box keeps from one frame to the next; the profile it shows is in the choices
// (SettingsChoices::profile).
struct CalibrationNote {
  bool on_battery = false;  // read again every few seconds, not at each frame
  std::int64_t battery_read_us = 0;
  std::string copied;  // the results "Copy the results" copied last: another measure is not copied yet
};

// The Calibration box. "Calibrate now" goes into actions (calibration_screen.h runs it); "Back to the
// calibrated profile" changes d and returns true: it applies at once, without "Apply".
bool calibration_section(PlaySettings& d, const SettingsChoices& choices, CalibrationNote& note,
                         std::vector<Input>& actions);

// The models a trial of the profile was played with: the profile keeps those of its chosen chain; for the
// other family, the Quality ones (finer) or those of the level a calibration takes, the estimated one.
CalibrationModels trial_models(const ChainCandidate& chain, const MachineCalibration& profile,
                               const SettingsChoices& choices);

// A row of the trials: Good, the machine keeps up with margin (the recommended one always does); Fair, it
// barely keeps up or barely misses; Poor, it does not keep up; Incomplete, a stage of the chain did not run
// (CandidateTrial::unplayed), which its frame rate says nothing of.
enum class TrialRating : std::uint8_t { Good, Fair, Poor, Incomplete };
TrialRating trial_rating(const CandidateTrial& trial, bool recommended);

// Advanced: the profile's trials, coloured by their margin; a row's Apply plays its chain in Custom and
// returns true.
bool calibration_trials(PlaySettings& d, const SettingsChoices& choices);

}  // namespace kirari::app::play
