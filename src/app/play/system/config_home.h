// The folders of the session under Linux (XDG Base Directory Specification,
// https://specifications.freedesktop.org/basedir-spec/latest/).
#pragma once

#include <filesystem>
#include <optional>
#include <vector>

namespace kirari::app::play {

// The user's configuration folder, where KDE keeps its files (kwinoutputconfig.json, kioslaverc):
// $XDG_CONFIG_HOME if it is absolute, otherwise ~/.config. Nothing without a known home folder.
std::optional<std::filesystem::path> config_home();
// The system's data folders ($XDG_DATA_DIRS, /usr/local/share and /usr/share without it), the first one
// first. Empty outside Linux.
std::vector<std::filesystem::path> system_data_dirs();

}  // namespace kirari::app::play
