// The "<name>.invalide-YYYYMMDD-HHMMSS" copies of a settings file set aside: without a cap, a disk that
// damages play.toml at each power cut would leave one per session.
#pragma once

#include <cstddef>
#include <filesystem>

namespace kirari::app::play {

inline constexpr std::size_t kKeptInvalidCopies = 3;

// Only keeps the kept most recent copies of path (the name's timestamp sorts like the date).
void prune_invalid_copies(const std::filesystem::path& path, std::size_t kept = kKeptInvalidCopies);

}  // namespace kirari::app::play
