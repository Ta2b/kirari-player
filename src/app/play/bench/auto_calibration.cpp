// When Auto calibrates on its own (auto_calibration.h).
#include "app/play/bench/auto_calibration.h"

#include <algorithm>
#include <chrono>

namespace kirari::app::play {

CalibrationDue calibration_due(const std::optional<MachineCalibration>& measured, const CalibrationHost& host,
                               const CalibrationFacts& facts) {
  if (!facts.auto_preset || facts.on_battery || !facts.wished) return CalibrationDue::None;
  const std::int64_t since = facts.today - facts.postponed_on;
  if (facts.postponed_on > 0 && since >= 0 && since < kCalibrationPostponeDays) return CalibrationDue::None;
  if (!measured) return CalibrationDue::Missing;
  if (calibration_use(*measured, host) != CalibrationUse::Followed) return CalibrationDue::Stale;
  if (calibration_driver_changed(*measured, host)) return CalibrationDue::DriverChanged;
  return CalibrationDue::None;
}

CalibrationWish wish_of(const core::Settings& engines, const std::vector<MachineCalibration>& measured) {
  if (engines.calibration_span || engines.calibration_rife)
    return CalibrationWish{.span = engines.calibration_span.value_or(true),
                           .rife = engines.calibration_rife.value_or(true)};
  for (const MachineCalibration& calibration : measured) {
    if (calibration.tried.empty()) continue;
    return CalibrationWish{
        .span = std::ranges::any_of(calibration.tried, [](const CandidateTrial& t) { return t.chain.span; }),
        .rife = std::ranges::any_of(calibration.tried, [](const CandidateTrial& t) { return t.chain.rife; })};
  }
  return {};
}

void keep_wish(core::Settings& engines, const CalibrationWish& wish) {
  engines.calibration_span = wish.span;
  engines.calibration_rife = wish.rife;
}

CalibrationWish stored_wish(const core::Settings& engines, const std::filesystem::path& data_dir) {
  if (engines.calibration_span || engines.calibration_rife) return wish_of(engines, {});
  return wish_of(engines, load_calibrations(data_dir));
}

std::int64_t today_days() {
  const auto today = std::chrono::floor<std::chrono::days>(std::chrono::system_clock::now());
  return today.time_since_epoch().count();
}

}  // namespace kirari::app::play
