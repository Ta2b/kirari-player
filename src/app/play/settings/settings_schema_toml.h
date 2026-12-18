// The play.toml table (settings_schema.h) on the toml++ side: reading a table, writing the settings, and
// turning them into text in menu order. Written in settings_schema.cpp, read by settings_toml.cpp.
#pragma once

#include <expected>
#include <string>

#include "app/play/settings/settings.h"

#ifndef TOML_EXCEPTIONS
#define TOML_EXCEPTIONS 0
#endif
#include <toml++-kirari/toml.hpp>

namespace kirari::app::play {

// The settings of a play.toml table: a missing key keeps its default, an unknown key is ignored, a faulty
// value refused by naming it (Refusal::key, "section.key"); then validate().
std::expected<PlaySettings, Refusal> settings_from_table(const toml::table& root);

// The table the file writes for these settings, version included.
toml::table settings_table(const PlaySettings& settings);

// The text of a play.toml table: the known sections and keys in menu order, then those a more recent version
// added.
std::string ordered_text(const toml::table& root);

}  // namespace kirari::app::play
