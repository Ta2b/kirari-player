// The series and the episode number read in an anime file name ("[Group] Title - 05 (1080p).mkv", "Title
// S02E05.mkv", "Title.EP05.mkv"): the question asked to AniList then AniSkip (aniskip.h). A best-effort
// reading, without a list of groups or series: a misread name finds nothing, it does not mislead.
#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace kirari::app::play {

struct EpisodeName {
  std::string title;  // without group, quality or number; the folder when the name only has the number
  int season = 0;     // 0: not written
  int episode = 0;    // from 1
  bool film = false;  // a film ("Title 2025 1080p"): without a number, counted as episode 1 online
  bool operator==(const EpisodeName&) const = default;
};

// The title and the episode of a name (without extension); without an episode number, a film if a year
// follows the title ("Chainsaw.Man.The.Movie.Reze.Arc.2025.1080p"); nothing otherwise.
std::optional<EpisodeName> episode_name(std::string_view stem, std::string_view folder = {});
std::optional<EpisodeName> file_episode_name(const std::filesystem::path& file);

// Two files of the same series: a title and a season read in both names, equal regardless of case. A mixed
// folder (episodes of different series, a film) has no neighbour for the themes.
bool same_series(const std::filesystem::path& a, const std::filesystem::path& b);

// What is searched for in AniList: the title, and "Season N" beyond the first season.
std::string series_search(const EpisodeName& name);

}  // namespace kirari::app::play
