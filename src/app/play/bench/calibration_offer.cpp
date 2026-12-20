// When Kirari offers its calibration (calibration_offer.h).
#include "app/play/bench/calibration_offer.h"

#include <cstdint>
#include <format>
#include <optional>
#include <sstream>
#include <string>

#include "app/play/bench/auto_bench.h"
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

// --- What playback announces ---

bool machine_changed(ProfileState state) {
  switch (state) {
    case ProfileState::OldVersion:
    case ProfileState::OtherCard:
    case ProfileState::OtherEngine:
    case ProfileState::OnBattery:
    case ProfileState::DriverChanged:
      return true;
    case ProfileState::Fresh:
    case ProfileState::Missing:
    case ProfileState::OtherChoices:
      return false;
  }
  return false;
}

std::string change_key(ProfileState state, const CalibrationHost& host) {
  const std::optional<std::uint32_t> branch = driver_major(host.driver);
  return std::format("{}|{}|{}|{}", static_cast<int>(state), host.gpu, host.on_cuda ? "cuda" : "vulkan",
                     branch ? std::to_string(*branch) : std::string());
}

std::string load_noticed(const std::filesystem::path& file) {
  const auto text = core::read_text_file_if_present(file);
  if (!text || !*text) return {};
  const toml::parse_result parsed = toml::parse(**text);
  if (!parsed) return {};
  return parsed.table()["calibration"]["noticed"].value_or(std::string());
}

std::expected<void, Refusal> save_noticed(const std::filesystem::path& file, std::string_view key) {
  toml::table root;
  if (const auto text = core::read_text_file_if_present(file); text && *text) {
    if (toml::parse_result parsed = toml::parse(**text)) root = std::move(parsed.table());
  }
  if (!root.contains("calibration") || !root["calibration"].is_table())
    root.insert_or_assign("calibration", toml::table{});
  root["calibration"].as_table()->insert_or_assign("noticed", std::string(key));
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
