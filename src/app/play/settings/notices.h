// notices.toml (paths::notices): what the player has already announced once. Each notice owns its keys; the
// others stay.
#pragma once

#include <expected>
#include <filesystem>
#include <string_view>

#ifndef TOML_EXCEPTIONS
#define TOML_EXCEPTIONS 0
#endif
#include <toml++/toml.hpp>

#include "core/types.h"

namespace kirari::app::play {

// Empty when the file is missing or damaged, which announces again. Refused when it is there but cannot be
// read (held by an antivirus): written over then, it would lose the other notices.
std::expected<toml::table, Refusal> read_notices(const std::filesystem::path& file);
std::expected<void, Refusal> write_notices(const std::filesystem::path& file, const toml::table& notices);
// The table of this name, created if it is not there.
toml::table& notice_section(toml::table& notices, std::string_view name);

}  // namespace kirari::app::play
