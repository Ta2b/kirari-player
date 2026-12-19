// The trial of an installed update (update_install.h): the swapped version has answered --version, but a
// crash further on (graphics driver, a backend module) only shows at a real launch. The files it replaced
// stay kept (update_swap.h) until a launch reaches a clean closing; two launches that do not bring the old
// version back and set the new one aside until a newer one. An installation cut in the middle (power cut, the
// process killed) is undone at the next launch.
#pragma once

#include <filesystem>
#include <string_view>

#include "app/play/system/update_install.h"

namespace kirari::app::play {

// Launches left to a new version before it is rolled back: the second that does not close cleanly is the
// last.
inline constexpr int kTrialLaunches = 2;

enum class TrialStep : std::uint8_t { Go, RolledBack };

// At the start of the user's launch (the player instance): counts this launch, or rolls back. RolledBack: the
// old version's files are back, the player starts again (main.cpp).
TrialStep begin_update_trial(const std::filesystem::path& state_file, const InstallPlace& place);
TrialStep begin_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                             std::string_view installed);

// At a clean closing: the version in trial proved itself, the old files go.
void end_update_trial(const std::filesystem::path& state_file, const InstallPlace& place);
void end_update_trial(const std::filesystem::path& state_file, const InstallPlace& place,
                      std::string_view installed);

}  // namespace kirari::app::play
