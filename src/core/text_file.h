// Whole text files: play.toml, settings.toml, user.toml, calibration.toml and the others. Writing goes
// through file_sync.h (write_text_atomically).
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <string>

#include "core/file_sync.h"  // IWYU pragma: export (write_text_atomically)
#include "core/types.h"

namespace kirari::core {

// A text file the player writes stays far below this size (the largest, a TSV store or the file list of an
// update package, holds a few hundred kilobytes). A larger one was replaced or damaged: it is refused rather
// than read whole on the session's thread.
inline constexpr std::uintmax_t kMaxTextFileBytes = std::uintmax_t{16} << 20U;

// Whole read of a regular file; FileUnreadable refusal if it is missing, cannot be read or exceeds max_bytes.
std::expected<std::string, Refusal> read_text_file(const std::filesystem::path& path,
                                                   std::uintmax_t max_bytes = kMaxTextFileBytes);
// Optional file: std::nullopt if it does not exist; FileUnreadable refusal if it exists but cannot be read,
// exceeds max_bytes, or if its existence cannot be established (permissions).
std::expected<std::optional<std::string>, Refusal> read_text_file_if_present(
    const std::filesystem::path& path, std::uintmax_t max_bytes = kMaxTextFileBytes);

}  // namespace kirari::core
