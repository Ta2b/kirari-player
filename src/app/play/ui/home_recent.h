// The "Resume" list in the home screen loop (home_screen.cpp): the resume memory read at opening, then what
// the drawn frame requested (open, remove, clear all).
#pragma once

#include <filesystem>
#include <optional>

#include <SDL3/SDL_events.h>

#include "app/play/ui/home_view.h"

namespace kirari::app::play {

struct HomeScreen;
struct HomeState;

// The resume memory as seen by the home screen; turned off by --no-resume or settings.toml, the list too.
struct RecentStore {
  std::filesystem::path file;  // resume.tsv
  bool on = false;
  void load(HomeView& view) const;
};

// The home screen's resume memory (resume.tsv next to play.toml), and view's list filled from it.
RecentStore recent_store(const HomeScreen& h, const HomeState& st, HomeView& view);

// A key of the list: ↑ and ↓ go through it, Enter opens the line they are on. False for another key. The
// arrows are always the list's, even empty: they turn the volume during playback, which nothing shows here.
bool recent_key(HomeView& view, const SDL_KeyboardEvent& key);

// The video of a line opened; a requested removal or clearing changes the memory and the list. Does not
// touch the video: a missing file, or a share that does not answer, is said by the probe that opens it, back
// on the home screen, where the line stays to be removed with a click.
std::optional<std::filesystem::path> recent_actions(HomeView& view, const RecentStore& store);

}  // namespace kirari::app::play
