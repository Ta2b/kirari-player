// The "Resume" list in the home screen loop (home_screen.cpp): the resume memory read at opening, then what
// the drawn frame requested (open, remove, clear all).
#pragma once

#include <filesystem>
#include <optional>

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

// The video of a clicked line; a requested removal or clearing changes the memory and the list. A missing
// file does not open: the home screen says so, and the line stays to be removed with a click. Only reads the
// disk for the clicked line.
std::optional<std::filesystem::path> recent_actions(HomeView& view, const RecentStore& store);

}  // namespace kirari::app::play
