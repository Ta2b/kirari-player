// A file readable by the user alone: the anime list tokens (list_accounts.h) and the curl configuration that
// carries them (web_query.h). It is created empty, reserved to the user (0600; under Windows, the settings
// folder in %APPDATA% already is), then filled, and renamed into place as core::write_text_atomically does:
// another account on the machine cannot read it at any moment.
#pragma once

#include <chrono>
#include <expected>
#include <filesystem>
#include <string_view>

#include "core/types.h"

namespace kirari::app::play {

std::expected<void, Refusal> write_private_file(const std::filesystem::path& path, std::string_view text);

// A name that does not exist yet in dir: prefix, sixteen random hexadecimal digits, suffix.
std::filesystem::path private_scratch_name(const std::filesystem::path& dir, std::string_view prefix,
                                           std::string_view suffix);

// A throwaway private file (curl's configuration, web_query.h): created new at path, 0600 from the start,
// without the sync and the rename of write_private_file, since it is removed as soon as it is read.
std::expected<void, Refusal> write_private_scratch(const std::filesystem::path& path, std::string_view text);

// Removes from dir the files named prefix…suffix older than age: the scratch files of a player killed before
// it could remove them.
void forget_stale_scratch(const std::filesystem::path& dir, std::string_view prefix, std::string_view suffix,
                          std::chrono::minutes age);

}  // namespace kirari::app::play
