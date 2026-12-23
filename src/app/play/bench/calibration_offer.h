// When Kirari speaks of its calibration: never measured behind the user's back. The first-launch assistant
// offers it, beside the settings estimated for the card and the user's own; afterwards only the user starts
// it (Video > General, the home screen). When this display's profile no longer fits the machine (another
// card or engine, an update that changed the engines, a measure taken on battery), Auto plays the card's
// estimate, and a notice says so when a video opens, once per change. A new driver is not such a change: it
// rarely slows a card, and asking again at each one would ask often for little. Video > General shows the
// same state (profile_state). Here the decision, pure, and the last change announced (notices.toml).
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
  Missing,       // never measured on this display
  OldVersion,    // measured by a version whose engines or verdict differ: an update
  OtherCard,     // measured on another graphics card
  OtherEngine,   // measured under Vulkan and played under CUDA, or the reverse
  OnBattery,     // measured on battery: a throttled card
  OtherChoices,  // measured for other stages, stability, kernel check or Vulkan precision than wanted now
};

// What the user wants measured now: the Auto stages (play.toml: auto_sharper, auto_smoother), the stability
// (TemporalFix, and whether at full size: about four times the cost of half size), "Check the kernels", whose
// absence can take slower kernels under Vulkan, and the precision of the Vulkan engines (docs/engines.md).
struct WantedMeasure {
  CalibrationWish wish;
  bool steady = false;
  bool steady_full = false;
  bool kernel_check = true;
  bool fast_precision = true;
};

// What these settings ask for.
WantedMeasure wanted_of(const PlaySettings& settings);

// measured: this display's calibration (load_calibration_at), nothing if there is none.
ProfileState profile_state(const std::optional<MachineCalibration>& measured, const CalibrationHost& host,
                           const WantedMeasure& wanted);

// --- What playback announces ---

// A profile measured on another machine than this one: another card or engine, an older version, a measure
// on battery. Neither a missing profile (the assistant offered it, the user chose) nor
// other choices (made in the settings, whose Calibration section says so) are announced.
bool machine_changed(ProfileState state);

// One change: the state, the machine it was seen on (its card and engine, not its driver) and the profile it
// concerns. A notice is due when it differs from the last one shown, so that a laptop that runs on one card
// then the other hears it once per card, not at each launch, and a driver update brings nothing new; a new
// profile that goes out of date the same way, after the next update for instance, is announced again.
std::string change_key(ProfileState state, const CalibrationHost& host,
                       const std::optional<MachineCalibration>& measured);

// The last change announced ([calibration] noticed in notices.toml); empty when the file is missing or does
// not read, which announces.
std::string load_noticed(const std::filesystem::path& file);
// Written over the file's other keys, which stay; refused when the file is there but cannot be read.
std::expected<void, Refusal> save_noticed(const std::filesystem::path& file, std::string_view key);

// --- Older versions ---

// The tastes an older version kept only in its calibrations (play.toml without auto_sharper and
// auto_smoother): those of the newest one that has trials; every stage without one.
CalibrationWish wish_of(const std::vector<MachineCalibration>& measured);

}  // namespace kirari::app::play
