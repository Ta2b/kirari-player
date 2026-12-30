// What the home screen shows and what it answers (home_screen.h): "Open a video", why the previous video
// could not be played, and the "Resume" list (recent_list.h). home/home_page.h draws the page, and
// PlayerUi::home the settings menu beside or over it.
#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "app/play/ui/recent_list.h"

namespace kirari::app::play {

struct HomeView {
  std::string problem;                       // the chosen video does not play: why; empty otherwise
  bool dialog_open = false;                  // the "Open a video" dialog is on screen
  bool open_file = false;                    // returned: "Open a video" clicked
  bool show_settings = false;                // returned: "Settings" clicked (menu closed)
  std::vector<RecentRow> recent;             // "Resume", empty if the resume memory is off
  std::optional<std::size_t> chosen_recent;  // the "Resume" line the arrows are on (recent_key)
  bool reveal_chosen = false;                // it has just moved: the page scrolls to it
  bool behind = false;                       // the menu covers the page, or a list is open: no arrows
  std::optional<std::size_t> open_recent;    // returned: a "Resume" line clicked
  bool from_start = false;                   // returned with it: from its beginning
  std::filesystem::path place;               // the folder Breeze's page shows; empty: all of them
  std::optional<std::size_t> forget_recent;  // returned: its × clicked
  bool forget_all = false;                   // returned: "Clear history" confirmed
  bool confirm_forget_all = false;           // "Clear history" is waiting for its confirmation
};

// The narrowest place, in points, where Classic's page stands next to the open menu; the window that leaves
// it one: the menu is then at its narrowest, 520 points and its margin (SettingsPanel::place).
inline constexpr float kHomeCardRoom = 420.0F;
inline constexpr float kHomeBesideMenu = kHomeCardRoom + 520.0F + 18.0F;

// The open settings menu, from its left edge to its right edge, in window pixels.
struct PanelSpan {
  float left = 0.0F;
  float right = 0.0F;
};

}  // namespace kirari::app::play
