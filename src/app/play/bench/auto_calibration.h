// Auto calibrates on its own: a user who never opens the settings still plays the chain measured on their
// machine. Before the first video of a launch in Auto, when no calibration of this machine is followed (none
// yet, made by an older version, on another card, display or engine, on battery) or the driver branch has
// changed, the player measures first (engine_screen.h: calibrate_on_screen), on mains power only. "Cancel and
// watch", or a calibration that fails, puts it off for a week. Here the decision, pure; the screen in
// player.cpp.
#pragma once

#include <cstdint>
#include <optional>

#include "app/play/bench/machine_calibration.h"
#include "chain/plan/calibrated_chain.h"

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
  std::int64_t today = 0;         // days since 1970-01-01
  std::int64_t postponed_on = 0;  // the day of the last cancel or failure (settings.toml); 0: never
};

CalibrationDue calibration_due(const std::optional<MachineCalibration>& measured, const CalibrationHost& host,
                               const CalibrationFacts& facts);

// The stages the earlier calibration tried: the wizard's tastes it was bounded by. Each search tries SPAN
// when it is wanted and RIFE when it is wanted (next_wished), so a stage absent from every trial was not
// wanted. Without an earlier calibration, or one without trials: every stage.
CalibrationWish wish_of(const std::optional<MachineCalibration>& measured);

// Today, in days since 1970-01-01 (the system clock).
std::int64_t today_days();

}  // namespace kirari::app::play
