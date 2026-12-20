// When Auto calibrates on its own (auto_calibration.h).
#include "app/play/bench/auto_calibration.h"

#include <algorithm>
#include <chrono>
#include <string>
#include <string_view>

namespace kirari::app::play {

CalibrationDue calibration_due(const std::optional<MachineCalibration>& measured, const CalibrationHost& host,
                               const CalibrationFacts& facts) {
  if (!facts.auto_preset || facts.on_battery || (!facts.wish.span && !facts.wish.rife))
    return CalibrationDue::None;
  const std::int64_t since = facts.today - facts.postponed_on;
  if (facts.postponed_on > 0 && since >= 0 && since < kCalibrationPostponeDays) return CalibrationDue::None;
  if (!measured) return CalibrationDue::Missing;
  if (calibration_use(*measured, host) != CalibrationUse::Followed) return CalibrationDue::Stale;
  if (tried_stages(*measured) != facts.wish) return CalibrationDue::Stale;
  if (stability_differs(*measured, facts.steady, facts.steady_full)) return CalibrationDue::Stale;
  if (calibration_driver_changed(*measured, host)) return CalibrationDue::DriverChanged;
  return CalibrationDue::None;
}

CalibrationWish wish_of(const std::vector<MachineCalibration>& measured) {
  for (const MachineCalibration& calibration : measured) {
    if (!calibration.tried.empty()) return tried_stages(calibration);
  }
  return {};
}

std::string postpone_key(const std::string& display, const CalibrationWish& wish, bool steady, bool full) {
  std::string stages;
  const auto add = [&](bool on, std::string_view name) {
    if (!on) return;
    if (!stages.empty()) stages += '+';
    stages += name;
  };
  add(wish.span, "sharper");
  add(wish.rife, "smoother");
  add(steady, full ? "steady-full" : "steady");
  return display + "/" + stages;
}

std::int64_t today_days() {
  const auto today = std::chrono::floor<std::chrono::days>(std::chrono::system_clock::now());
  return today.time_since_epoch().count();
}

}  // namespace kirari::app::play
