// The home screen: "kirari" launched without a file, and shown again at the end of a video (ends_at_home).
// The window shows the settings menu, all its tabs, and "Open a video" (SDL_ShowOpenFileDialog); a file
// dropped on the window also starts playback, like the one the Finder opens with Kirari.app under macOS (SDL
// returns it as SDL_EVENT_DROP_FILE). The settings changed here are kept as during playback: play.toml,
// user.toml (shortcuts), settings.toml (engines).
#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "app/play/live/chain.h"
#include "app/play/player/options.h"
#include "app/play/player/player.h"
#include "app/play/player/player_engines.h"
#include "app/play/player/relaunch_target.h"
#include "app/play/screen/placebo_screen.h"
#include "app/play/session/input.h"
#include "app/play/settings/settings.h"
#include "app/play/ui/ui.h"
#include "core/settings.h"
#include "core/types.h"

union SDL_Event;

namespace kirari::app::play {

struct HomeScreen {
  PlaceboScreen& screen;
  PlayerUi& ui;
  const PlayOptions& options;
  const PlayerPaths& paths;
  std::filesystem::path settings_path;  // play.toml
};

// What the home screen reads and keeps.
struct HomeState {
  PlaySettings& saved;      // play.toml, rewritten when a setting changes
  core::Settings& engines;  // settings.toml
  std::size_t& next_key;
  SnapshotPlan& snapshot;
  std::optional<PlayFile> start;  // the video chosen by PlayFile: instant and pause
  RelaunchTracks session;         // what a restart asked here keeps of the session (relaunch_target.h)
};

// What a dropped path is, from its extension alone, without touching the disk. Pure.
DropKind drop_kind(const std::filesystem::path& path);
// The file of an SDL_EVENT_DROP_FILE and what it is (Dropped, input.h), by its extension alone; nothing for
// another event, nor for a video that follows another one opened with it (opened_together.h, which can also
// name another of them instead). Calls raise_for_forwarded.
std::optional<Dropped> dropped(const SDL_Event& event);
// The window comes to the front when the event is a file forwarded by another launch (single_instance.h).
void raise_for_forwarded(const SDL_Event& event);
// The video dropped on the home screen; nothing for a folder or another file, which its card then names.
std::optional<std::filesystem::path> dropped_on_home(HomeView& view, Dropped drop);

// The videos dropped on the window, or forwarded by a second launch, during a wait that opens none
// (assistant, engine installation, calibration): they are kept and given back to SDL's queue at the end, from
// where the next loop reads them like a drop. Otherwise, the event would be consumed and lost while the
// second launch answered "ok" and closed. The window comes to the front in every case.
class DeferredDrops {
 public:
  DeferredDrops() = default;
  ~DeferredDrops();
  DeferredDrops(const DeferredDrops&) = delete;
  DeferredDrops& operator=(const DeferredDrops&) = delete;
  // True if the event is a drop (it goes no further); a video is kept, the rest is set aside.
  bool keep(const SDL_Event& event);
  // The kept paths, the oldest first. For the tests.
  const std::vector<std::string>& files() const { return files_; }
  // Gives the last one, the one that counts, back to SDL's queue now; the list empties.
  void release();

 private:
  std::vector<std::string> files_;
};

// The home screen until a video is chosen; nothing if the user quits. problem: why the previous video could
// not be played, empty otherwise.
std::expected<std::optional<std::filesystem::path>, Refusal> run_home(const HomeScreen& h, HomeState& state,
                                                                      const std::string& problem);

}  // namespace kirari::app::play
