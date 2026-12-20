// When Kirari offers its calibration (calibration_offer.h).
#include "app/play/bench/calibration_offer.h"

#include <sstream>
#include <string>

#include "core/file_sync.h"
#include "core/text_file.h"

#ifndef TOML_EXCEPTIONS
#define TOML_EXCEPTIONS 0
#endif
#include <toml++-kirari/toml.hpp>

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
      facts.driven || facts.wizard_ran || facts.asked_recently)
    return false;
  return wish.span || wish.rife;
}

// --- Once a day ---

bool asked_recently(std::int64_t asked_unix, std::int64_t now_unix) {
  return asked_unix > 0 && now_unix >= asked_unix && now_unix - asked_unix < kAskAgainSeconds;
}

std::int64_t load_question_time(const std::filesystem::path& file) {
  const auto text = core::read_text_file_if_present(file);
  if (!text || !*text) return 0;
  const toml::parse_result parsed = toml::parse(**text);
  if (!parsed) return 0;
  return parsed.table()["calibration"]["asked"].value_or(std::int64_t{0});
}

std::expected<void, Refusal> save_question_time(const std::filesystem::path& file, std::int64_t asked_unix) {
  toml::table root;
  if (const auto text = core::read_text_file_if_present(file); text && *text) {
    if (toml::parse_result parsed = toml::parse(**text)) root = std::move(parsed.table());
  }
  if (!root.contains("calibration") || !root["calibration"].is_table())
    root.insert_or_assign("calibration", toml::table{});
  root["calibration"].as_table()->insert_or_assign("asked", asked_unix);
  std::ostringstream out;
  out << root << '\n';
  return core::write_text_atomically(file, out.str());
}

// --- Older versions ---

CalibrationWish wish_of(const std::vector<MachineCalibration>& measured) {
  for (const MachineCalibration& calibration : measured) {
    if (!calibration.tried.empty()) return tried_stages(calibration);
  }
  return {};
}

}  // namespace kirari::app::play
