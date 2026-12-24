// The updates at launch (update_choice.h), on the player's window, after the assistant and before the home
// screen or the first video: nothing about updates happens without the user seeing it.
//
//   No network here: the check runs on the updates thread (update_thread.h). A newer version an earlier check
//   found: in "Ask before installing", it is offered with the installed version and its notes (Install now,
//   Skip this version, Remind me later); in "Install automatically", it is installed without a question, or
//   left for a later launch when the network is away: the video does not wait for a click.
//   Installing shows the download and the preparation with a bar (Cancel), then says that the player
//   restarts: the closing swaps the files (update_install.h: signature, size and SHA-256 checked, self-test,
//   rollback) and the new version starts, on the same video, in trial (update_trial.h). A copy the player
//   cannot replace (system package) gets no screen, only playback's notice. Nothing in "Never", and nothing
//   on a restart of the player (a setting, a lost GPU, an update installed or undone).
//
//   "Restart to install" (General > Application) on a download that a video left unprepared shows the same
//   screen before the restart: the window does not go for the seconds the unpacking takes.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>

#include "app/play/player/player.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/system/update_thread.h"
#include "app/play/ui/ui.h"

namespace kirari::app::play {

struct UpdateScreen {
  PlaceboScreen& screen;
  PlayerUi& ui;
  const PlayerPaths& paths;
  std::filesystem::path settings_path;   // play.toml
  std::filesystem::path file;            // the launch's video, reopened after the restart; empty: none
  std::optional<std::int64_t> start_us;  // and where --start places it
  bool relaunched = false;               // the player restarted itself (--relaunched=)
};

enum class LaunchUpdate : std::uint8_t {
  Go,       // nothing to install, skipped, later, cancelled or failed: the launch goes on
  Restart,  // the update is ready and asked for: play() returns, the closing installs it and relaunches
  Closed,   // the window closed
};

// Only for the user's player (PlayerPaths::updates); the caller leaves out scripted runs. news.offered is set
// when a version was put in front of the user, so playback does not announce it again.
LaunchUpdate run_launch_update(const UpdateScreen& s, UpdateNews& news);

// Before a restart, the window still open and no video playing: prepares the download it was asked to install
// (update_install.h, prepare_asked), with the same bar. Nothing to prepare: no screen. Cancelled or failed,
// the restart goes on without the installation. False: the window closed, the player does not come back.
bool prepare_asked_update(const UpdateScreen& s);

}  // namespace kirari::app::play
