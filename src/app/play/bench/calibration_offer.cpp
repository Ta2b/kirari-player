// When Kirari offers its calibration (calibration_offer.h).
#include "app/play/bench/calibration_offer.h"

namespace kirari::app::play {

WantedMeasure wanted_of(const PlaySettings& settings) {
  return {.wish = {.span = settings.auto_sharper, .rife = settings.auto_smoother},
          .steady = settings.temporal_fix != TemporalFix::Off,
          .steady_full = settings.temporal_fix_full};
}

ProfileState profile_state(const std::optional<MachineCalibration>& measured, const CalibrationHost& host,
                           const WantedMeasure& wanted) {
  if (!measured) return ProfileState::Missing;
  switch (calibration_use(*measured, host)) {
    case CalibrationUse::OldVersion:
      return ProfileState::OldVersion;
    case CalibrationUse::OnBattery:
      return ProfileState::OnBattery;
    case CalibrationUse::OtherMachine:
      // The same card on another display: the file read is an older one, by height or the single file
      // (load_calibration_at); this display was never measured.
      return measured->gpu == host.gpu ? ProfileState::Missing : ProfileState::OtherCard;
    case CalibrationUse::OtherEngine:
      return ProfileState::OtherEngine;
    case CalibrationUse::Followed:
      break;
  }
  if (calibration_driver_changed(*measured, host)) return ProfileState::DriverChanged;
  if (tried_stages(*measured) != wanted.wish ||
      stability_differs(*measured, wanted.steady, wanted.steady_full))
    return ProfileState::OtherChoices;
  return ProfileState::Fresh;
}

bool offer_at_startup(ProfileState state, const StartupFacts& facts, const CalibrationWish& wish) {
  if (state == ProfileState::Fresh || !facts.auto_preset || !facts.offer || facts.on_battery ||
      facts.driven || facts.wizard_ran)
    return false;
  return wish.span || wish.rife;
}

CalibrationWish wish_of(const std::vector<MachineCalibration>& measured) {
  for (const MachineCalibration& calibration : measured) {
    if (!calibration.tried.empty()) return tried_stages(calibration);
  }
  return {};
}

}  // namespace kirari::app::play
