// The trial of an installed update (update_install.h): the swapped version has answered --version, but a
// crash further on (graphics driver, a backend module) only shows at a real launch. The files it replaced
// stay kept (update_swap.h) until it proves itself: a clean closing, or a minute of video. Two launches that
// ended in a crash (the session.open mark, problem_report.h) bring the old version back and set the new one
// aside until a newer one; a closing by the system or an error that the player reports are not crashes. An
// installation cut in the middle (power cut, the process killed) is undone at the next launch.
//
// The version in trial is the one that judges itself: a crash before begin_update_trial (the first steps of
// main) is not seen. It runs as early as the single instance allows.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string_view>

#include "app/play/system/update_install.h"

namespace kirari::app::play {

// Crashed launches of a new version before it is rolled back.
inline constexpr int kTrialFailures = 2;
// Seconds of video that prove a new version as well as a clean closing.
inline constexpr int kTrialPlaySeconds = 60;

enum class TrialStep : std::uint8_t {
  Go,
  Relaunch,  // the old files are back, or another process just installed: the player starts again (main.cpp)
};

// At the start of the user's launch (the player instance), before anything is loaded from the player's
// folder. previous_crashed: the last session ended without closing (problem_report.h). Waits while another
// process of the player installs.
TrialStep begin_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                             bool previous_crashed);
TrialStep begin_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                             bool previous_crashed, std::string_view installed);

// A clean closing, or kTrialPlaySeconds of video: the version in trial proved itself, the old files go.
void end_update_trial(const std::filesystem::path& state_file, const InstallPlace& place);
void end_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                      std::string_view installed);

}  // namespace kirari::app::play
