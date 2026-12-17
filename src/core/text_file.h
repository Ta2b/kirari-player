// Whole text files: play.toml, settings.toml, user.toml, calibration.toml and the others. Writing goes
// through file_sync.h (write_text_atomically).
#pragma once

#include <expected>
#include <filesystem>
#include <optional>
#include <string>

#include "core/file_sync.h"  // IWYU pragma: export (write_text_atomically)
#include "core/types.h"

namespace kirari::core {

// Whole read of a regular file; FileUnreadable refusal if it is missing or cannot be read.
std::expected<std::string, Refusal> read_text_file(const std::filesystem::path& path);
// Optional file: std::nullopt if it does not exist; FileUnreadable refusal if it exists but cannot be read,
// or if its existence cannot be established (permissions).
std::expected<std::optional<std::string>, Refusal> read_text_file_if_present(
    const std::filesystem::path& path);

}  // namespace kirari::core
