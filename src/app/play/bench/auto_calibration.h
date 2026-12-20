// Auto calibrates on its own: a user who never opens the settings still plays the chain measured on their
// machine. Before the first video of a launch in Auto, and before the next one when the Auto stages or the
// stability change, when no calibration of this machine is followed (none yet, made by an older version, on
// another card, display or engine, on battery), it measured other stages or stability, or the driver branch
// has changed, the player measures first (engine_screen.h: calibrate_on_screen), on mains power only. "Cancel
// and watch", closing the window, or a calibration that fails or is still not followed, puts it off for a
// week on that display. It measures the stages the user wants (play.toml: auto_sharper, auto_smoother) with
// their stability, on every display and card. Here the decision, pure; the screen in engine_screen.cpp,
// called from player.cpp.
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
                  // measured on battery; or it measured other stages than the user's tastes now, or
                  // another stability
  DriverChanged,  // followed, but the driver branch changed since (calibration_driver_changed)
};

struct CalibrationFacts {
  bool auto_preset = false;  // the Auto preset; Custom and the fixed presets are the user's choice
  bool on_battery = false;   // a throttled card would bound Auto too low
  // The user's tastes: a calibration that measured other stages is measured again; neither SPAN nor RIFE:
  // nothing to measure.
  CalibrationWish wish;
  // TemporalFix wanted, and at full size: a calibration measured otherwise is measured again.
  bool steady = false;
  bool steady_full = false;
  std::int64_t today = 0;  // days since 1970-01-01
  // The day of the last cancel or failure on this display for these stages and stability (settings.toml:
  // calibration_put_off, postpone_key); 0: never.
  std::int64_t postponed_on = 0;
};

// A postponement holds from its day for kCalibrationPostponeDays; a day ahead of today (a
// clock set back) does not hold, otherwise Auto would wait until the clock catches up.
CalibrationDue calibration_due(const std::optional<MachineCalibration>& measured, const CalibrationHost& host,
                               const CalibrationFacts& facts);

// The tastes an older version kept only in its calibrations (play.toml without auto_sharper and
// auto_smoother): those of the newest one that has trials; every stage without one.
CalibrationWish wish_of(const std::vector<MachineCalibration>& measured);

// A postponement's key: the display and what was to be measured ("1080p-144hz/sharper+smoother+steady"). A
// stage ticked again or stability changed is a new measure, which a cancel of the old one does not put off.
std::string postpone_key(const std::string& display, const CalibrationWish& wish, bool steady, bool full);

// Today, in days since 1970-01-01 (the system clock).
std::int64_t today_days();

}  // namespace kirari::app::play
