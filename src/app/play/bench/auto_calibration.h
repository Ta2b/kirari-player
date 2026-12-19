// Auto calibrates on its own: a user who never opens the settings still plays the chain measured on their
// machine. Before the first video of a launch in Auto, when no calibration of this machine is followed (none
// yet, made by an older version, on another card, display or engine, on battery) or the driver branch has
// changed, the player measures first (engine_screen.h: calibrate_on_screen), on mains power only. "Cancel and
// watch", closing the window, or a calibration that fails or is still not followed, puts it off for a week.
// It measures the stages the user wants (play.toml: auto_sharper, auto_smoother), on every display and card,
// and measures again when they change. Here the decision, pure; the screen in engine_screen.cpp, called from
// player.cpp.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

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
                  // measured on battery; or it measured other stages than the user's tastes now
  DriverChanged,  // followed, but the driver branch changed since (calibration_driver_changed)
};

struct CalibrationFacts {
  bool auto_preset = false;  // the Auto preset; Custom and the fixed presets are the user's choice
  bool on_battery = false;   // a throttled card would bound Auto too low
  // The user's tastes: a calibration that measured other stages is measured again; neither SPAN nor RIFE:
  // nothing to measure.
  CalibrationWish wish;
  std::int64_t today = 0;         // days since 1970-01-01
  std::int64_t postponed_on = 0;  // the day of the last cancel or failure (settings.toml); 0: never
  // The display of this opening and the one the postponement was made on (display_key): another display
  // is not put off by it. Empty postponed_display (an older settings.toml): every display.
  std::string display;
  std::string postponed_display;
};

// A postponement holds from its day for kCalibrationPostponeDays, on its display; a day ahead of today (a
// clock set back) does not hold, otherwise Auto would wait until the clock catches up.
CalibrationDue calibration_due(const std::optional<MachineCalibration>& measured, const CalibrationHost& host,
                               const CalibrationFacts& facts);

// The stages a calibration measured (the tastes it was bounded by): each search tries SPAN when it is wanted
// and RIFE when it is wanted (next_wished), so a stage absent from every trial was not wanted. Without
// trials, every stage.
CalibrationWish tried_stages(const MachineCalibration& calibration);
// The tastes an older version kept only in its calibrations (play.toml without auto_sharper and
// auto_smoother): those of the newest one that has trials; every stage without one.
CalibrationWish wish_of(const std::vector<MachineCalibration>& measured);

// Today, in days since 1970-01-01 (the system clock).
std::int64_t today_days();

}  // namespace kirari::app::play
