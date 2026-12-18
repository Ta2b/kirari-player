// A file readable by the user alone: the anime list tokens (list_accounts.h) and the curl configuration that
// carries them (web_query.h). It is created empty, reserved to the user (0600; under Windows, the settings
// folder in %APPDATA% already is), then filled, and renamed into place as core::write_text_atomically does:
// another account on the machine cannot read it at any moment.
#pragma once

#include <expected>
#include <filesystem>
#include <string_view>

#include "core/types.h"

namespace kirari::app::play {

std::expected<void, Refusal> write_private_file(const std::filesystem::path& path, std::string_view text);

// A name that does not exist yet in dir: prefix, sixteen random hexadecimal digits, suffix.
std::filesystem::path private_scratch_name(const std::filesystem::path& dir, std::string_view prefix,
                                           std::string_view suffix);

}  // namespace kirari::app::play
