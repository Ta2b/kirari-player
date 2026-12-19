// The player's updates thread (updater.h, update_install.h): the check and the download in the background,
// outside playback.
#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <thread>

#include "app/play/i18n/i18n.h"
#include "app/play/system/updater.h"
#include "onnx/key_lock.h"

namespace kirari::app::play {

struct PlayerPaths;

// The update notice, announced once per launch: at the first video if the thread has already answered,
// otherwise as soon as it answers, during playback. In "Install automatically", it waits for the download.
struct UpdateNews {
  std::filesystem::path file;         // update.toml
  std::atomic<bool> shown{false};     // the notice has appeared
  std::atomic<bool> fresh{false};     // set by the thread: there is something to tell
  std::atomic<bool> installs{false};  // set by the thread: this copy installs its updates itself
  // Set by the thread: the closing installs the prepared update over this copy (not another copy's).
  std::atomic<bool> ready_here{false};
  // New frames shown while the video is not paused (player_run.cpp): what the trial of a new version counts.
  std::atomic<std::int64_t> frames_played{0};
  // True only once: something to tell and the notice has not appeared yet.
  bool take_unseen() { return fresh.exchange(false) && !shown.exchange(true); }
  // A version ready to install, or a version available that the player will not install itself.
  bool worth_telling(const UpdateState& state, UpdateMode mode) const;
};

// The notice: the version installed at closing (ready_here), otherwise the version available.
i18n::Translated update_notice(const UpdateState& state, bool ready_here);
// The notice of this launch, once: an update installed or undone (update.toml's notice), the first time
// "Install automatically" applies, otherwise update_notice when worth telling.
std::optional<i18n::Translated> take_update_notice(UpdateNews& news, UpdateMode mode);

// At launch if it is due, then again every 30 minutes as long as the player stays open (the "at launch"
// frequency does not check again); during playback (playing), it waits for the end of the video. In "Install
// automatically", a newer version is then downloaded, bounded in rate during a video, and prepared once no
// video plays; the leftovers of the last installation go at the first round. The mode and the frequency are
// read again from play.toml at each round: "Never" chosen in the assistant or in General applies at once. The
// thread stops with the player.
std::jthread start_update_check(const std::filesystem::path& settings_path, const PlayerPaths& paths,
                                std::atomic<bool>& playing, UpdateNews& news);

// A version in trial (update_trial.h): kTrialProofSeconds of video prove this launch, kTrialPlaySeconds the
// version, whose old files then go. Nothing to watch otherwise.
std::jthread start_trial_watch(const PlayerPaths& paths, const UpdateNews& news);

// The two threads of the updates, both stopped with the player.
struct UpdateThreads {
  std::jthread check;
  std::jthread trial;
};
UpdateThreads start_update_threads(const std::filesystem::path& settings_path, const PlayerPaths& paths,
                                   std::atomic<bool>& playing, UpdateNews& news);

// Something for the closing to do: a trial of this copy to close, or an update to install. Otherwise the
// closing takes no lock (main.cpp).
bool update_work_at_close(const std::filesystem::path& settings_path, const PlayerPaths& paths,
                          bool closed_cleanly);
// When the player closes, after the updates thread has stopped, the install lock held (held): a clean
// closing ends the trial of the version in place (update_trial.h), then the prepared update is installed if
// the mode is still "Install automatically" (update_install.h).
void install_update_at_close(const std::filesystem::path& settings_path, const PlayerPaths& paths,
                             bool closed_cleanly, const onnx::KeyLock& held);

}  // namespace kirari::app::play
