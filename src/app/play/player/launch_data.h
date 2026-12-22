// The player's data at launch, before the window: the interface's language, the folders of an earlier version
// moved, the leftovers tidied up, the registration followed (main.cpp).
#pragma once

#include <filesystem>

#include "app/play/system/default_player.h"

namespace kirari::app::play {

// The interface's language, from play.toml only read (no file set aside, no merge base): what the launch says
// before play() loads the settings, an update undone or still installing, is in that language too.
void set_launch_language(const std::filesystem::path& settings_file);

// Where the heavy data and the caches live, once those of an earlier version are moved.
struct DataPlaces {
  std::filesystem::path heavy;
  std::filesystem::path cache;
};

// Determines the two locations and, in normal playback, takes back the data of an earlier version there.
DataPlaces locate_launch_data(const std::filesystem::path& data, const std::filesystem::path& home,
                              const std::filesystem::path& xdg_cache, bool normal_launch);
DataPlaces settle_data(const std::filesystem::path& data, const PlayerPlace& place, bool normal_launch);

}  // namespace kirari::app::play
