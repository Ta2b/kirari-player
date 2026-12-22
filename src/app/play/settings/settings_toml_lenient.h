// The lenient reading of play.toml (parse_settings_lenient, settings_toml.cpp) and the merge at rewrite:
// drop_offending and keep_unknown_keys (settings_toml_lenient.cpp), keep_rejected_values and
// apply_own_changes (settings_merge.cpp).
#pragma once

#include <cstdint>
#include <expected>
#include <string>
#include <vector>

#include "app/play/settings/settings.h"

#ifndef TOML_EXCEPTIONS
#define TOML_EXCEPTIONS 0
#endif
#include <toml++-kirari/toml.hpp>

namespace kirari::app::play {

// The file version this player writes: a more recent one keeps its keys at rewrite.
inline constexpr std::int64_t kSettingsVersion = 2;

// The lenient reading of play.toml (settings_toml.cpp) when a refusal does not name a key of the file:
// removes from root the first key (otherwise the first section) whose removal lifts this refusal, and notes
// it in dropped; false if none. A new version of the player does not reset the whole file to the defaults for
// a value it no longer accepts.
using TableReader = std::expected<PlaySettings, Refusal> (*)(const toml::table&);
bool drop_offending(toml::table& root, const Refusal& refusal, std::vector<std::string>* dropped,
                    const TableReader& read);

// The keys of existing that read does not read (those of a more recent version of the player) go into fresh,
// the table the player is going to write. A key is kept when removing it from existing changes nothing in
// what read derives from it, and fresh does not already have it. Nothing is kept if existing cannot be read.
void keep_unknown_keys(toml::table& fresh, const toml::table& existing, const TableReader& read);

// Lenient reading of root (parse_settings_lenient): the refused values are removed from it, root keeps the
// rest.
std::expected<PlaySettings, Refusal> read_settings_lenient(toml::table& root,
                                                           std::vector<std::string>* dropped);

// The values of existing that the lenient reading set aside (pruned: what is left of it), a new value of a
// known key, go back as they are into fresh, as long as fresh keeps in their place what the lenient reading
// had made of them (read_back: the settings read, formatted). Going back to an older version does not reset
// to the defaults an engine or a preset of the more recent one. In a file that is not newer (newer_file
// false), only the names of a list's choices (setting_names) go back: another refused value is dropped.
// Returns the number dropped.
int keep_rejected_values(toml::table& fresh, const toml::table& existing, const toml::table& pruned,
                         const toml::table& read_back, bool newer_file);

// The keys this process changed from before (what it read or wrote) to now go into disk, the file as another
// process may have rewritten it in the meantime; its other keys stay. A key of before missing from now is
// removed from disk. Arrays count as one value.
void apply_own_changes(toml::table& disk, const toml::table& before, const toml::table& now);

}  // namespace kirari::app::play
