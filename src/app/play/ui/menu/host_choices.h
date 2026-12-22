// The settings menu's fields that only depend on the machine, filled on the home screen as during playback.
#pragma once

#include <filesystem>
#include <optional>

#include "app/play/player/player.h"
#include "app/play/screen/display_edid.h"
#include "app/play/ui/menu/settings_panel.h"

namespace kirari::app::play {

class PlaceboScreen;

// The menu's fields that only depend on the machine (card, tier, screen, sound outputs, folders, default
// player): the same on the home screen and during playback. display: the window's screen according to its
// EDID; settings_dir: the folder of play.toml and bench.toml.
void fill_host_choices(SettingsChoices& choices, const PlaceboScreen& screen,
                       const std::optional<DisplayFacts>& display, const PlayerPaths& paths,
                       const std::filesystem::path& settings_dir);

// The window's screen, as the menu shows it and builds "Auto" for.
struct MenuScreen {
  double hz = 0.0;  // 0: unknown
  int height = 0;   // in pixels; 0: unknown
  int width = 0;
  std::optional<DisplayFacts> facts;  // nothing: its EDID does not read
};
// The menu's fields that follow the window's screen, with the calibration Auto follows there: when the menu's
// choices are filled, then when the screen or its refresh rate changes during playback (display_follow.h).
// VRR is set apart: its arming goes through VrrWatch.
void fill_screen_choices(SettingsChoices& choices, const MenuScreen& screen);

// This display's calibration profile and whether Auto follows it, from the machine and the screen already in
// choices.
void read_calibration(SettingsChoices& choices);

// What changes during the session: the sound outputs, whether Kirari is the default player (the system's
// first answer is asynchronous: read again, it ends up appearing), and the calibration profile (a measure
// writes it, and the menu may open again before the video has).
void refresh_host_choices(SettingsChoices& choices);

}  // namespace kirari::app::play
