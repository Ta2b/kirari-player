// The "<name>.invalide-YYYYMMDD-HHMMSS" copies of a settings file set aside: without a cap, a disk that
// damages play.toml at each power cut would leave one per session.
#pragma once

#include <cstddef>
#include <filesystem>
#include <vector>

namespace kirari::app::play {

// The one cap, for the copies made at launch (player.cpp) and during the session (settings_toml.cpp).
inline constexpr std::size_t kKeptInvalidCopies = 5;

// The copies of path set aside, oldest first (the name's timestamp sorts like the date). An entry that cannot
// be read while listing ends the list, never throws: the caller can run on the settings writer's thread.
std::vector<std::filesystem::path> invalid_copies(const std::filesystem::path& path);

// wanted if nothing is there, otherwise wanted with "-2", "-3"... : two copies made in the same second, or a
// "play.toml.v1" set aside twice, never replace each other.
std::filesystem::path unused_name(const std::filesystem::path& wanted);

// A free "<path>.invalide-YYYYMMDD-HHMMSS" name for a copy made now.
std::filesystem::path invalid_copy_name(const std::filesystem::path& path);

// Only keeps the kept most recent copies of path.
void prune_invalid_copies(const std::filesystem::path& path, std::size_t kept = kKeptInvalidCopies);

}  // namespace kirari::app::play
