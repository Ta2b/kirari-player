// The player's updates in the session (updater.h, update_install.h): the check again while the player stays
// open, which only announces, the trial of a version just installed, and the work of the closing.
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
// otherwise as soon as it answers, during playback. Not for a version the launch screen already offered.
struct UpdateNews {
  std::filesystem::path file;        // update.toml
  std::atomic<bool> shown{false};    // the notice has appeared
  std::atomic<bool> fresh{false};    // set by the thread: there is something to tell
  std::atomic<bool> offered{false};  // set by the launch screen (update_screen.h): the user already chose
  // Set by the thread: a prepared update waits for "Restart to install" on this copy (not another copy's).
  std::atomic<bool> ready_here{false};
  // New frames shown while the video is not paused (player_run.cpp): what the trial of a new version counts.
  std::atomic<std::int64_t> frames_played{0};
  // True only once: something to tell and the notice has not appeared yet.
  bool take_unseen() { return fresh.exchange(false) && !shown.exchange(true); }
  // A version ready to install here, or a version available, that the launch screen did not offer and that
  // the user neither skipped nor put off.
  bool worth_telling(const UpdateState& state, UpdateMode mode) const;
};

// A download asked from General > Application ended ready to install here: playback says so once, the menu
// closed or not (player_run.cpp), as take_ready_announce returns true once.
void announce_ready_here();
bool take_ready_announce();

// The notice: the version ready to install (ready_here), otherwise the version available.
i18n::Translated update_notice(const UpdateState& state, bool ready_here);
// The notice of this launch, once: an update installed or undone (update.toml's notice), otherwise
// update_notice when worth telling.
std::optional<i18n::Translated> take_update_notice(UpdateNews& news, UpdateMode mode);

// The end of one of the thread's check rounds. spent: the session's single "at every launch" check is used
// up, which only an answer from the server does; a round in mode Never, during a video or without network
// leaves it to a later round (after no answer, update_due waits kUpdateRetrySeconds). look_again_soon: the
// next round, 30 seconds later, looks again rather than 30 minutes later: a switch from Never in the menu or
// the end of the video applies at once.
struct CheckRoundEnd {
  bool spent = false;
  bool look_again_soon = false;
};
CheckRoundEnd end_of_check_round(UpdateMode mode, UpdateFrequency frequency, bool may_check,
                                 const UpdateState& before, const UpdateState& after, std::int64_t now_unix);

// The check, off the launch's critical path: at the first round, beside the opening of the video, then every
// 30 minutes as long as the player stays open if it is due ("daily", "weekly"; "at every launch" checks
// once, until the server answers: end_of_check_round), later rounds never during a video. A newer version is
// only announced, nothing is downloaded. Every 30 seconds without a video, a download a video left unprepared
// is unpacked (prepare_downloaded). The mode and the frequency are read again from play.toml at each round:
// "Never" applies at once. The leftovers of the last installation go at the first round. relaunched: a
// restart of the player, which "at every launch" does not check again. The thread stops with the player.
std::jthread start_update_check(const std::filesystem::path& settings_path, const PlayerPaths& paths,
                                std::atomic<bool>& playing, UpdateNews& news, bool relaunched);

// A version in trial (update_trial.h): kTrialProofSeconds of video prove this launch, kTrialPlaySeconds the
// version, whose old files then go. Nothing to watch otherwise.
std::jthread start_trial_watch(const PlayerPaths& paths, const UpdateNews& news);

// The two threads of the updates, both stopped with the player.
struct UpdateThreads {
  std::jthread check;
  std::jthread trial;
};
UpdateThreads start_update_threads(const std::filesystem::path& settings_path, const PlayerPaths& paths,
                                   std::atomic<bool>& playing, UpdateNews& news, bool relaunched);

// Something for the closing to do: a trial of this copy to close, or an update the user asked for (installed
// if the player restarts, forgotten otherwise). Otherwise the closing takes no lock (main.cpp).
bool update_work_at_close(const PlayerPaths& paths, bool closed_cleanly);
// When the player closes, after the updates thread has stopped, the install lock held (held): a clean
// closing ends the trial of the version in place (update_trial.h), then, if the player restarts and the user
// asked for it (UpdateState::install_asked), the prepared update is installed (update_install.h). The request
// is forgotten in any case: a closing without a restart installs nothing, nor does a later one.
void install_update_at_close(const PlayerPaths& paths, bool closed_cleanly, bool restarting,
                             const onnx::KeyLock& held);
// The closing could not take the install lock (why): what the user asked for is not installed, and the next
// video says so.
void update_held_back(const PlayerPaths& paths, bool restarting, const Refusal& why);

}  // namespace kirari::app::play
