// The user's keyboard shortcuts: the [keys] section of user.toml, in the player's data folder (core/keys.h).
// The rest of user.toml (removed profiles) is ignored.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include "core/keys.h"

namespace kirari::app::play {

class Controls;

// The [keys] shortcuts, for the screens and playback. As long as apply_user_keys has not been called, they
// are the default shortcuts. A faulty entry is ignored alone (log, then note_ignored_keys): the other
// redefinitions hold. A text that is not TOML: the default shortcuts, said the same way.
void apply_user_keys(std::string_view user_toml);
// Reads user.toml if it exists and applies its [keys]; missing or unreadable: the default shortcuts.
void load_user_keys(const std::filesystem::path& user_toml);
const core::KeyMap& configured_keys();
// The key [keys] binds to this action, as the tooltips name it; nothing without one.
std::optional<std::string> key_name(core::Action action);
// Says on screen, once and at the interface's first message, what the last read left out: a file that gave no
// shortcut, or each ignored entry. A shortcut that does not respond has a visible reason.
void note_ignored_keys(Controls& controls);

}  // namespace kirari::app::play
