// The folders of the session; the contract is in config_home.h.
#include "app/play/system/config_home.h"

#include <cstdlib>
#include <string_view>
#include <utility>

#include <SDL3/SDL_filesystem.h>

#include "core/text.h"

namespace kirari::app::play {

std::optional<std::filesystem::path> config_home() {
  // The standard: a relative value is invalid and is ignored.
  if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg != nullptr && *xdg != '\0')  // env: system
    if (std::filesystem::path path(xdg); path.is_absolute()) return path;
  const char* home = SDL_GetUserFolder(SDL_FOLDER_HOME);
  if (home == nullptr) return std::nullopt;
  return std::filesystem::path(home) / ".config";
}

std::vector<std::filesystem::path> system_data_dirs() {
  std::vector<std::filesystem::path> dirs;
#if defined(__linux__)
  const char* xdg = std::getenv("XDG_DATA_DIRS");  // env: system
  const std::string_view listed =
      xdg != nullptr && *xdg != '\0' ? std::string_view(xdg) : "/usr/local/share:/usr/share";
  for (const std::string_view dir : core::split(listed, ':'))
    if (std::filesystem::path path(dir); path.is_absolute()) dirs.push_back(std::move(path));
#endif
  return dirs;
}

}  // namespace kirari::app::play
