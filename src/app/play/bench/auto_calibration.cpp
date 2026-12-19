// When Auto calibrates on its own (auto_calibration.h).
#include "app/play/bench/auto_calibration.h"

#include <algorithm>
#include <chrono>

namespace kirari::app::play {

CalibrationDue calibration_due(const std::optional<MachineCalibration>& measured, const CalibrationHost& host,
                               const CalibrationFacts& facts) {
  if (!facts.auto_preset || facts.on_battery || (!facts.wish.span && !facts.wish.rife))
    return CalibrationDue::None;
  const std::int64_t since = facts.today - facts.postponed_on;
  const bool here = facts.postponed_display.empty() || facts.postponed_display == facts.display;
  if (facts.postponed_on > 0 && here && since >= 0 && since < kCalibrationPostponeDays)
    return CalibrationDue::None;
  if (!measured) return CalibrationDue::Missing;
  if (calibration_use(*measured, host) != CalibrationUse::Followed) return CalibrationDue::Stale;
  if (tried_stages(*measured) != facts.wish) return CalibrationDue::Stale;
  if (calibration_driver_changed(*measured, host)) return CalibrationDue::DriverChanged;
  return CalibrationDue::None;
}

CalibrationWish wish_of(const std::vector<MachineCalibration>& measured) {
  for (const MachineCalibration& calibration : measured) {
    if (!calibration.tried.empty()) return tried_stages(calibration);
  }
  return {};
}

CalibrationWish tried_stages(const MachineCalibration& calibration) {
  if (calibration.tried.empty()) return {};
  return CalibrationWish{
      .span = std::ranges::any_of(calibration.tried, [](const CandidateTrial& t) { return t.chain.span; }),
      .rife = std::ranges::any_of(calibration.tried, [](const CandidateTrial& t) { return t.chain.rife; })};
}

std::int64_t today_days() {
  const auto today = std::chrono::floor<std::chrono::days>(std::chrono::system_clock::now());
  return today.time_since_epoch().count();
}

}  // namespace kirari::app::play
