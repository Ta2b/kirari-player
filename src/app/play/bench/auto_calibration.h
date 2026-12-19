// Auto calibrates on its own: a user who never opens the settings still plays the chain measured on their
// machine. Before the first video of a launch in Auto, when no calibration of this machine is followed (none
// yet, made by an older version, on another card, display or engine, on battery) or the driver branch has
// changed, the player measures first (engine_screen.h: calibrate_on_screen), on mains power only. "Cancel and
// watch", closing the window, or a calibration that fails or is still not followed, puts it off for a week.
// It measures the stages the wizard's tastes keep (settings.toml), on every display and card. Here the
// decision, pure, and the tastes read back (stored_wish); the screen in engine_screen.cpp, called from
// player.cpp.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

#include "app/play/bench/machine_calibration.h"
#include "chain/plan/calibrated_chain.h"
#include "core/settings.h"

namespace kirari::app::play {

// The days a cancelled or failed automatic calibration waits before it is offered again.
inline constexpr std::int64_t kCalibrationPostponeDays = 7;

// Why Auto calibrates before this video. None: it plays at once.
enum class CalibrationDue : std::uint8_t {
  None,
  Missing,        // never measured at this display height
  Stale,          // the measure is not followed (calibration_use): older version, other machine or engine,
                  // measured on battery
  DriverChanged,  // followed, but the driver branch changed since (calibration_driver_changed)
};

struct CalibrationFacts {
  bool auto_preset = false;       // the Auto preset; Custom and the fixed presets are the user's choice
  bool on_battery = false;        // a throttled card would bound Auto too low
  bool wished = true;             // a stage to measure: with neither SPAN nor RIFE wanted, nothing to measure
  std::int64_t today = 0;         // days since 1970-01-01
  std::int64_t postponed_on = 0;  // the day of the last cancel or failure (settings.toml); 0: never
};

// A postponement holds from its day for kCalibrationPostponeDays; a day ahead of today (a clock set back)
// does not hold, otherwise Auto would wait until the clock catches up.

CalibrationDue calibration_due(const std::optional<MachineCalibration>& measured, const CalibrationHost& host,
                               const CalibrationFacts& facts);

// The stages Auto's own calibration measures: the wizard's tastes kept in settings.toml; written by an older
// version without them, those the earlier calibrations tried (any display: a new screen has none of its
// own). Each search tries SPAN when it is wanted and RIFE when it is wanted (next_wished), so a stage absent
// from every trial of a calibration was not wanted. Nothing known: every stage.
CalibrationWish wish_of(const core::Settings& engines, const std::vector<MachineCalibration>& measured);
// The same, kept in settings.toml.
void keep_wish(core::Settings& engines, const CalibrationWish& wish);
// wish_of with the calibrations of the data folder (machine_calibration.h: load_calibrations): what Auto
// plays (auto_config.h: Machine::wish_span, wish_rife) and every calibration measures.
CalibrationWish stored_wish(const core::Settings& engines, const std::filesystem::path& data_dir);

// Today, in days since 1970-01-01 (the system clock).
std::int64_t today_days();

}  // namespace kirari::app::play
