// When Kirari offers its calibration: never measured behind the user's back. At startup, once per launch, in
// Auto, on mains power, when this display's calibration profile is missing or no longer matches the machine
// (another card, engine or driver branch, an update that changed the engines, a measure taken on battery) or
// the user's choices (the Auto stages, the stability), Kirari asks first and says why; at most once a day
// (kAskAgainSeconds), and "Don't offer again" unticks play.toml's offer_calibration. The screen is in
// ui/calibration_screen.h; Video > General shows the same state (profile_state). Here the decision, pure, and
// the instant of the last question (startup-offers.toml).
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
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

// What the startup question depends on besides the profile.
struct StartupFacts {
  bool auto_preset = false;     // Custom and the fixed presets are the user's own: nothing is offered
  bool offer = true;            // play.toml: offer_calibration
  bool on_battery = false;      // a throttled card would bound Auto too low: asked at a launch on mains power
  bool driven = false;          // trials, snapshots, benchmarks, a separate data folder
  bool wizard_ran = false;      // the first-launch assistant has just offered it
  bool asked_recently = false;  // the question was shown less than kAskAgainSeconds ago
  bool video_waiting = false;   // a video given at launch opens after the question: "Later" says it
};

// Is the calibration offered at this startup? Never with neither stage wanted: nothing to measure.
bool offer_at_startup(ProfileState state, const StartupFacts& facts, const CalibrationWish& wish);

// --- Once a day ---

// The startup question at most once a day, whatever its answer: someone who opens episode after episode by
// double-clicking them meets it at the first one, not at each. Twenty hours: the next evening for someone who
// watches at about the same hour.
inline constexpr std::int64_t kAskAgainSeconds = std::int64_t{20} * 3600;

// Shown at asked_unix (0: never), launched at now_unix: too recent to ask again. A clock set back asks rather
// than waiting for it to catch up.
bool asked_recently(std::int64_t asked_unix, std::int64_t now_unix);

// The instant of the last startup question ([calibration] asked in startup-offers.toml); 0 when the file is
// missing or does not read, which asks.
std::int64_t load_question_time(const std::filesystem::path& file);
// Written over the file's other keys, which stay.
std::expected<void, Refusal> save_question_time(const std::filesystem::path& file, std::int64_t asked_unix);

// --- Older versions ---

// The tastes an older version kept only in its calibrations (play.toml without auto_sharper and
// auto_smoother): those of the newest one that has trials; every stage without one.
CalibrationWish wish_of(const std::vector<MachineCalibration>& measured);

}  // namespace kirari::app::play
