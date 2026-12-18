// The settings menu's fields that only depend on the machine, filled on the home screen as during playback.
#pragma once

#include <filesystem>

#include "app/play/player/player.h"
#include "app/play/ui/menu/settings_panel.h"

namespace kirari::app::play {

class PlaceboScreen;

// The menu's fields that only depend on the machine (card, tier, sound outputs, folders, default player): the
// same on the home screen and during playback. settings_dir: the folder of play.toml and bench.toml.
void fill_host_choices(SettingsChoices& choices, const PlaceboScreen& screen, const PlayerPaths& paths,
                       const std::filesystem::path& settings_dir);

// What changes during the session: the sound outputs, and whether Kirari is the default player (the system's
// first answer is asynchronous: read again, it ends up appearing).
void refresh_host_choices(SettingsChoices& choices);

}  // namespace kirari::app::play
