// The updates at launch (update_choice.h), on the player's window, after the assistant and before the home
// screen or the first video: nothing about updates happens without the user seeing it.
//
//   A check when one is due; past a moment, on screen ("Checking for updates", Skip). Then a newer version:
//   in "Ask before installing", it is offered with the installed version and its notes (Install now, Skip
//   this version, Remind me later); in "Install automatically", it is installed without a question.
//   Installing shows the download and the preparation with a bar (Cancel), then says that the player
//   restarts: the closing swaps the files (update_install.h: signature, size and SHA-256 checked, self-test,
//   rollback) and the new version starts, on the same video, in trial (update_trial.h). A copy the player
//   cannot replace (system package) gets no screen, only playback's notice. Nothing in "Never". A restart of
//   the player does not check again (launch_step decides from what update.toml knows).
#pragma once

#include <cstdint>
#include <filesystem>

#include "app/play/player/player.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/system/update_thread.h"
#include "app/play/ui/ui.h"

namespace kirari::app::play {

struct UpdateScreen {
  PlaceboScreen& screen;
  PlayerUi& ui;
  const PlayerPaths& paths;
  std::filesystem::path settings_path;  // play.toml
  std::filesystem::path file;           // the launch's video, reopened after the restart; empty: none
  bool relaunched = false;              // the player restarted itself (--relaunched=)
};

enum class LaunchUpdate : std::uint8_t {
  Go,       // nothing to install, skipped, later, cancelled or failed (said on screen): the launch goes on
  Restart,  // the update is ready and asked for: play() returns, the closing installs it and relaunches
  Closed,   // the window closed
};

// Only for the user's player (PlayerPaths::updates); the caller leaves out scripted runs. news.offered is set
// when a version was put in front of the user, so playback does not announce it again; news.screen_shown when
// the screen appeared at all, so that another launch screen waits for a later launch.
LaunchUpdate run_launch_update(const UpdateScreen& s, UpdateNews& news);

}  // namespace kirari::app::play
