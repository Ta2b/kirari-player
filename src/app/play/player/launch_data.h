// The player's data at launch, before the window: the interface's language, the folders of an earlier version
// moved, the leftovers tidied up, the registration followed (main.cpp).
#pragma once

#include <expected>
#include <filesystem>
#include <string>

#include "app/play/system/default_player.h"
#include "core/types.h"

namespace kirari::app::play {

// The interface's language, from play.toml only read (no file set aside, no merge base): what the launch says
// before play() loads the settings, an update undone or still installing, is in that language too.
void set_launch_language(const std::filesystem::path& settings_file);

// The uninstaller's --unregister: the registration goes, and settings.toml, which the user may keep, no
// longer says it was done, for register_again.
std::expected<std::string, Refusal> unregister_for_good(const PlayerPlace& place,
                                                        const std::filesystem::path& engine_settings);
// At launch: a player whose assistant is done but which settings.toml says is not registered (installed again
// after an uninstall) registers, as the assistant did the first time. True if it did. One removed from
// "Open with" by the user stays out: that does not touch settings.toml.
bool register_again(const PlayerPlace& place, const std::filesystem::path& engine_settings);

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
