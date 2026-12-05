// Le dossier de configuration de l'utilisateur sous Linux, où KDE range ses fichiers (kwinoutputconfig.json,
// kioslaverc) : $XDG_CONFIG_HOME s'il est absolu, sinon ~/.config (XDG Base Directory Specification,
// https://specifications.freedesktop.org/basedir-spec/latest/).
#pragma once

#include <filesystem>
#include <optional>

namespace kirari::app::play {

// Rien sans dossier personnel connu.
std::optional<std::filesystem::path> config_home();

}  // namespace kirari::app::play
