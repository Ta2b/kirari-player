// The user's configuration folder under Linux, where KDE keeps its files (kwinoutputconfig.json, kioslaverc):
// $XDG_CONFIG_HOME if it is absolute, otherwise ~/.config (XDG Base Directory Specification,
// https://specifications.freedesktop.org/basedir-spec/latest/).
#pragma once

#include <filesystem>
#include <optional>

namespace kirari::app::play {

// Nothing without a known home folder.
std::optional<std::filesystem::path> config_home();

}  // namespace kirari::app::play
