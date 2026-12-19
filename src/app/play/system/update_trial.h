// The trial of an installed update (update_install.h): the swapped version has answered --version, but a
// failure further on (graphics driver, screen, a backend module, a setting it refuses) only shows at a real
// launch. The files it replaced stay kept (update_swap.h) until it proves itself: a clean closing after it
// played a video, or a minute of video. A launch that ends before it plays a video, whatever the end (a
// crash, an error the player reports, the process killed, the system shutting down), is a failure: two bring
// the old version back and set the new one aside until a newer one, which then installs as usual. A launch
// closed cleanly without a video counts for nothing, up to kTrialLaunches launches without proof. An
// installation cut in the middle (power cut, the process killed) is undone at the next launch of that copy.
//
// The version in trial is the one that judges itself: a crash before begin_update_trial (the first steps of
// main) is not seen. It runs as early as the single instance allows.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string_view>

#include "app/play/system/update_install.h"
#include "onnx/key_lock.h"

namespace kirari::app::play {

// Failed launches of a new version before it is rolled back.
inline constexpr int kTrialFailures = 2;
// Launches without proof, failed or not, before it is rolled back.
inline constexpr int kTrialLaunches = 6;
// Seconds of video that prove a launch (it is no longer a failure, however it ends).
inline constexpr int kTrialProofSeconds = 5;
// Seconds of video that prove the new version as well as a clean closing.
inline constexpr int kTrialPlaySeconds = 60;

enum class TrialStep : std::uint8_t {
  Go,
  Relaunch,  // the old files are back, or another process just installed: the player starts again (main.cpp)
};

// At the start of the user's launch (the player instance), before anything is loaded from the player's
// folder. Waits as long as another process of the player installs: the lock goes with that process.
TrialStep begin_update_trial(const std::filesystem::path& state_file, const InstallPlace& place);
TrialStep begin_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                             std::string_view installed);

// kTrialProofSeconds of video: this launch of the version in trial is not a failure.
void prove_trial_launch(const std::filesystem::path& state_file, const InstallPlace& place);
void prove_trial_launch(const std::filesystem::path& state_file, const InstallPlace& place,
                        std::string_view installed);

// kTrialPlaySeconds of video: the version in trial proved itself, the old files go.
void end_update_trial(const std::filesystem::path& state_file, const InstallPlace& place);
void end_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                      std::string_view installed);
// A clean closing, the install lock held (held): the same if this launch played a video, nothing otherwise.
void close_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                        const onnx::KeyLock& held);
void close_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                        const onnx::KeyLock& held, std::string_view installed);

}  // namespace kirari::app::play
