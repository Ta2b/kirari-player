// The home screen's frame (home_screen.h): "Open a video", the invitation to drop a file on the window, why
// the previous video could not be played, and the "Resume" list (recent_list.h). The settings menu is drawn
// next to it (PlayerUi::home).
#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "app/play/ui/recent_list.h"

struct ImTextureData;

namespace kirari::app::play {

class HomeStills;

struct HomeView {
  std::string problem;                       // the chosen video does not play: why; empty otherwise
  bool dialog_open = false;                  // the "Open a video" dialog is on screen
  bool open_file = false;                    // returned: "Open a video" clicked
  bool show_settings = false;                // returned: "Settings" clicked (menu closed)
  std::vector<RecentRow> recent;             // "Resume", empty if the resume memory is off
  std::optional<std::size_t> chosen_recent;  // the "Resume" line the arrows are on (recent_key)
  bool reveal_chosen = false;                // it has just moved: the card scrolls to it
  bool behind = false;                       // the menu covers the card, or a list is open: no arrows
  std::optional<std::size_t> open_recent;    // returned: a "Resume" line clicked
  bool from_start = false;                   // returned with it: from its beginning
  std::filesystem::path place;               // the folder Breeze's page shows; empty: all of them
  std::optional<std::size_t> forget_recent;  // returned: its × clicked
  bool forget_all = false;                   // returned: "Clear history" confirmed
  bool confirm_forget_all = false;           // "Clear history" is waiting for its confirmation
};

// The narrowest place, in points, where the card stands next to the open menu; the window that leaves it one:
// the menu is then at its narrowest, 520 points and its margin (SettingsPanel::place).
inline constexpr float kHomeCardRoom = 420.0F;
inline constexpr float kHomeBesideMenu = kHomeCardRoom + 520.0F + 18.0F;

// The open settings menu, from its left edge to its right edge, in window pixels.
struct PanelSpan {
  float left = 0.0F;
  float right = 0.0F;
};

// In the current ImGui frame. Classic: a card, in the middle of the largest place the menu leaves next to it
// if it is open (it moves), otherwise of the window. Taller than the window, it scrolls. logo: the logo's
// texture, null if it was not decoded (the title stays alone). The other themes: a page over the whole window
// (home/home_page.h), under the menu.
void draw_home(HomeView& view, HomeStills& stills, float scale, std::optional<PanelSpan> settings,
               ImTextureData* logo);

}  // namespace kirari::app::play
