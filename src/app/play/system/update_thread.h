// The player's updates thread (updater.h): the check in the background, outside playback.
#pragma once

#include <atomic>
#include <filesystem>
#include <thread>

namespace kirari::app::play {

struct PlayerPaths;

// The "version available" notice, announced once per launch: at the first video if the check has already
// answered, otherwise as soon as it answers, during playback.
struct UpdateNews {
  std::filesystem::path file;      // update.toml
  std::atomic<bool> shown{false};  // the notice has appeared
  std::atomic<bool> fresh{false};  // set by the thread: a more recent version has just been seen
  // True only once: a version is seen and the notice has not appeared yet.
  bool take_unseen() { return fresh.exchange(false) && !shown.exchange(true); }
};

// At launch if it is due, then again every 30 minutes as long as the player stays open (the "at launch"
// frequency does not check again); during playback (playing), it waits for the end of the video. The mode and
// the frequency are read again from play.toml at each round: "Never" chosen in the assistant or in General
// applies at once. The thread stops with the player.
std::jthread start_update_check(const std::filesystem::path& settings_path, const PlayerPaths& paths,
                                std::atomic<bool>& playing, UpdateNews& news);

}  // namespace kirari::app::play
