// The series and the episode number read in an anime file name ("[Group] Title - 05 (1080p).mkv", "Title
// S02E05.mkv", "Title.EP05.mkv"): the question asked to AniList then AniSkip (aniskip.h). A best-effort
// reading, without a list of groups or series: a misread name finds nothing, it does not mislead.
#pragma once

#include <compare>
#include <cstdint>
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
  // Of season 0 ("S00E02", a "Specials" folder): its number is not one of the series' episodes.
  bool special = false;
  int year =
      0;  // written after the title ("(2019)", "2025 1080p"), which tells a version of the series; 0: none
  bool operator==(const EpisodeName&) const = default;
};

// A folder as the readers below take it, after the one above it ("Frieren/Season 1"): it gives the title of a
// name that only has the number, and a folder that only says the season leaves the title to the one above.
std::string naming_folder(const std::filesystem::path& dir);

// The title and the episode of a name (without extension); without an episode number, a film if a year
// follows the title ("Chainsaw.Man.The.Movie.Reze.Arc.2025.1080p"); nothing otherwise, nor for an episode 00,
// a file of several episodes ("S01E01E02") or a special ("SP01"), which no single number names online.
std::optional<EpisodeName> episode_name(std::string_view stem, std::string_view folder = {});
std::optional<EpisodeName> file_episode_name(const std::filesystem::path& file);

// Two numbers joined by a bare "-". The name alone often leaves three readings, which the other names of the
// folder tell apart (episodes.cpp): "1-05" and "01-05" are a season and its episode, "01-02" and "01-12" the
// episodes of one file, "05-24" an episode out of a total.
enum class PairMeaning : std::uint8_t { Range, SeasonEpisode, OfTotal };
struct NumberPair {
  int first = 0;
  int second = 0;
  int part = 0;                            // of the second one ("1-12.5": 500)
  std::optional<int> season;               // written beside them: "S2 05-24"
  PairMeaning alone = PairMeaning::Range;  // the likeliest when no other name of the folder tells
  bool spelled = false;                    // surely a season and its episode: "1-05", "Season 01-05"
  auto operator<=>(const NumberPair&) const = default;
};

// A word that says the number of an episode by itself: "S01E04", "EP02", "2x05", "02v2", "05A".
bool numbers_episode(std::string_view word);

// The place of an episode in its series, to order a folder whatever the release group: the title in lower
// case, the season (an unwritten one is the first, 0 holds the specials, "SP01" included), the number and its
// decimals in thousandths ("12.5": 500), the last number of a file of several episodes ("01-02"). Nothing for
// a name without an episode number, a film included.
struct EpisodePlace {
  std::string series;
  int year = 0;  // "(2019)", which tells a series from its first version; 0: not written
  int season = 1;
  int episode = 0;
  int part = 0;
  int last = 0;                    // episode for a single one
  std::optional<NumberPair> pair;  // joined numbers, read here by what the name alone says
  auto operator<=>(const EpisodePlace&) const = default;
};
std::optional<EpisodePlace> episode_place(std::string_view stem, std::string_view folder = {});
// The place of a name whose episode is the number a height or a codec could give: "Conan 2 264" is episode 2
// of "Conan" by itself, but the 264th of "Conan 2" beside its 263rd, which only the folder tells
// (episodes.cpp). Nothing without such a number.
std::optional<EpisodePlace> place_by_picture_number(std::string_view stem, std::string_view folder = {});
// The place of a name by the number the title of the episode follows, when the name alone prefers a later
// one: "12 - Jupiter Jazz 1" is episode 1 of "12 - Jupiter Jazz" by itself, as "86 - Eighty Six 10" is the
// tenth of its series, but the twelfth of its folder beside "11 - Toys in the Attic". Nothing when both
// agree.
std::optional<EpisodePlace> place_before_title(std::string_view stem, std::string_view folder = {});
// The place of joined numbers read again with this meaning; nothing if the season written beside them denies
// it.
std::optional<EpisodePlace> read_as(EpisodePlace place, PairMeaning meaning);

// Two names of the same series: the title, regardless of case, and the season. A year in both tells two
// versions apart; one name alone often writes it.
bool same_series(const EpisodeName& a, const EpisodeName& b);
// Two files of the same series, read in both names. A mixed folder (episodes of different series, a film) has
// no neighbour for the themes.
bool same_series(const std::filesystem::path& a, const std::filesystem::path& b);
// The episode whose credits a file is compared with: the next one of the folder when it is of the same
// series, otherwise the previous one; the last episode of a series often stands before another series.
std::optional<std::filesystem::path> theme_neighbour(const std::filesystem::path& file,
                                                     const std::optional<std::filesystem::path>& next,
                                                     const std::optional<std::filesystem::path>& previous);

// What is searched for in AniList: the title, and "Season N" beyond the first season.
std::string series_search(const EpisodeName& name);

}  // namespace kirari::app::play
