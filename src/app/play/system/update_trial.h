// The trial of an installed update (update_install.h): the swapped version has answered --version, but a
// failure further on (graphics driver, screen, a backend module, a setting it refuses) only shows at a real
// launch. The files it replaced stay kept (update_swap.h) until it proves itself: a clean closing after it
// played a video, or a minute of video. A launch that ends before it plays a video, whatever the end (a
// crash, an error the player reports, the process killed, the system shutting down), is a failure: two bring
// the old version back and set the new one aside until a newer one, which then installs as usual. A launch
// closed cleanly without a video counts for nothing, up to kTrialLaunches launches without proof. An
// installation cut in the middle (power cut, the process killed) is undone at the next launch of that copy.
// The trial is the copy's own (update_record.h): it follows a folder that moves, and another copy sharing
// update.toml neither reads nor changes it. A rollback that could not finish stops the launch and is tried
// again at the next one, by the version in trial or the one it replaced; a version installed by hand over the
// copy settles the kept files instead. The version it replaced may also be a player started from the old
// files just before the swap: the player in place then answers for the new version (update_selftest.h).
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
// Seconds during which the video advances on screen (new frames, not paused) that prove a launch: it is no
// longer a failure, however it ends.
inline constexpr int kTrialProofSeconds = 5;
// The same, that prove the new version as well as a clean closing.
inline constexpr int kTrialPlaySeconds = 60;

enum class TrialStep : std::uint8_t {
  Go,
  Relaunch,  // the old files are back, or another process installed: the player starts again (main.cpp)
  Busy,      // another process still installs after kInstallLockWait: the launch says so and stops
  Broken,    // a rollback could not finish (a file held): the folder is mixed, the launch says so and stops
};

// At the start of the user's launch (the player instance), before anything is loaded from the player's
// folder. Waits, up to kInstallLockWait, while another process of the player installs; the files of other
// launches are then kept for the player that starts again (keep_files_for_relaunch).
TrialStep begin_update_trial(const std::filesystem::path& state_file, const InstallPlace& place);
TrialStep begin_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                             std::string_view installed);

// kTrialProofSeconds of video: this launch of the version in trial is not a failure.
void prove_trial_launch(const InstallPlace& place);
void prove_trial_launch(const InstallPlace& place, std::string_view installed);

// kTrialPlaySeconds of video: the version in trial proved itself, the old files go (under the install lock,
// in the folder of state_file).
void end_update_trial(const std::filesystem::path& state_file, const InstallPlace& place);
void end_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                      std::string_view installed);
// A clean closing, the install lock held (held): the same if this launch played a video, nothing otherwise.
void close_update_trial(const InstallPlace& place, const onnx::KeyLock& held);
void close_update_trial(const InstallPlace& place, const onnx::KeyLock& held, std::string_view installed);
// The version in trial in this copy, with no rollback due: what the closing or the watch may confirm.
bool on_trial_here(const InstallPlace& place, std::string_view installed);

}  // namespace kirari::app::play
