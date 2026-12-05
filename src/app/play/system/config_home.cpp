// Le dossier de configuration de l'utilisateur ; le contrat est dans config_home.h.
#include "app/play/system/config_home.h"

#include <cstdlib>

#include <SDL3/SDL_filesystem.h>

namespace kirari::app::play {

std::optional<std::filesystem::path> config_home() {
  // La norme : une valeur relative est invalide et s'ignore.
  if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg != nullptr && *xdg != '\0')  // env: système
    if (std::filesystem::path path(xdg); path.is_absolute()) return path;
  const char* home = SDL_GetUserFolder(SDL_FOLDER_HOME);
  if (home == nullptr) return std::nullopt;
  return std::filesystem::path(home) / ".config";
}

}  // namespace kirari::app::play
