// The opening and the ending found by comparing episodes (theme_search.h), kept so as not to listen to the
// episodes again at each opening: themes.tsv, next to play.toml, one line per video (size, opening, ending in
// microseconds, -1 for nothing, then the absolute path). A search that found nothing is kept too. A replaced
// video (other size) is searched again; beyond kThemeEntries, the oldest ones are forgotten.
#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <optional>

#include "app/play/session/chapters.h"
#include "core/types.h"

namespace kirari::app::play {

inline constexpr std::size_t kThemeEntries = 2000;

// What is kept for this file, or nothing if it was never searched.
std::optional<EpisodeThemes> cached_themes(const std::filesystem::path& store,
                                           const std::filesystem::path& file);

// The same thing, with finished false for an interrupted search (the video closed before the end): its gaps
// remain to be searched.
struct CachedThemes {
  EpisodeThemes themes;
  bool finished = true;
};
std::optional<CachedThemes> cached_search(const std::filesystem::path& store,
                                          const std::filesystem::path& file);

// Keeps the result of a search for this file (it replaces the previous one); finished false: a search not
// finished yet, what is missing will be searched at the next opening.
std::expected<void, Refusal> remember_themes(const std::filesystem::path& store,
                                             const std::filesystem::path& file, const EpisodeThemes& themes,
                                             bool finished = true);

// Keeps for the neighbouring episode what the comparison found for it, only if both the opening and the
// ending are there: an empty or partial entry would prevent it from being compared with its other neighbour.
std::expected<void, Refusal> remember_neighbour_themes(const std::filesystem::path& store,
                                                       const std::filesystem::path& neighbour,
                                                       const EpisodeThemes& themes);

}  // namespace kirari::app::play
