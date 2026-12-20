// When Kirari speaks of its calibration: never measured behind the user's back. The first-launch assistant
// offers it, beside the settings estimated for the card and the user's own; afterwards only the user starts
// it (Video > General, the home screen). When this display's profile no longer fits the machine (another
// card or engine, an update that changed the engines, a measure taken on battery), Auto plays the card's
// estimate; a new driver branch keeps the profile. A notice says which when a video opens, once per change.
// Video > General shows the same state (profile_state). Here the decision, pure, and the last change
// announced (notices.toml).
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/bench/machine_calibration.h"
#include "chain/plan/calibrated_chain.h"

namespace kirari::app::play {

// This display's calibration profile against the machine and the user's choices now. Fresh: up to date.
enum class ProfileState : std::uint8_t {
  Fresh,
  Missing,        // never measured on this display
  OldVersion,     // measured by a version whose engines or verdict differ: an update
  OtherCard,      // measured on another graphics card
  OtherEngine,    // measured under Vulkan and played under CUDA, or the reverse
  OnBattery,      // measured on battery: a throttled card
  DriverChanged,  // a new driver branch since the measure
  OtherChoices,   // measured for other stages or another stability than the ones wanted now
};

// What the user wants measured now: the Auto stages (play.toml: auto_sharper, auto_smoother) and the
// stability (TemporalFix, and whether at full size: about four times the cost of half size).
struct WantedMeasure {
  CalibrationWish wish;
  bool steady = false;
  bool steady_full = false;
};

// What these settings ask for.
WantedMeasure wanted_of(const PlaySettings& settings);

// measured: this display's calibration (load_calibration_at), nothing if there is none.
ProfileState profile_state(const std::optional<MachineCalibration>& measured, const CalibrationHost& host,
                           const WantedMeasure& wanted);

// --- What playback announces ---

// A profile measured on another machine than this one: another card, engine or driver branch, an older
// version, a measure on battery. Neither a missing profile (the assistant offered it, the user chose) nor
// other choices (made in the settings, whose Calibration section says so) are announced.
bool machine_changed(ProfileState state);

// One change: the state and the machine it was seen on, the driver by its branch. A notice is due when it
// differs from the last one shown, so that a laptop that runs on one card then the other hears it once per
// card, not at each launch, and a minor driver update (every few weeks on a rolling distribution) brings
// nothing new.
std::string change_key(ProfileState state, const CalibrationHost& host);

// The last change announced ([calibration] noticed in notices.toml); empty when the file is missing or does
// not read, which announces.
std::string load_noticed(const std::filesystem::path& file);
// Written over the file's other keys, which stay.
std::expected<void, Refusal> save_noticed(const std::filesystem::path& file, std::string_view key);

// --- Older versions ---

// The tastes an older version kept only in its calibrations (play.toml without auto_sharper and
// auto_smoother): those of the newest one that has trials; every stage without one.
CalibrationWish wish_of(const std::vector<MachineCalibration>& measured);

}  // namespace kirari::app::play
