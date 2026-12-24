// Which of AniList's candidates (anilist.h) a file name means. A search always answers with the closest words
// it knows: its first series is another one for a live-action show ("Friends" gives "Sexfriend"), and the old
// version of a remade one. A candidate is taken only when one of its titles is the file's, at the year and
// the season the name says, and its number of episodes does not deny it; without one, nothing is shown on
// Discord nor asked to AniSkip.
#pragma once

#include <optional>
#include <span>
#include <string>
#include <string_view>

#include "app/play/session/anilist.h"
#include "app/play/session/episode_name.h"

namespace kirari::app::play {

struct SeriesMatch {
  AniListSeries series;
  // False when the name says a season that no candidate says: this is the right title, not surely the right
  // season ("One Piece - S21E1085", a single series on AniList).
  bool season_found = true;
  // False when another question to AniList could find better: a season said of a longer title only, or a year
  // AniList does not know.
  bool sure = true;
  bool operator==(const SeriesMatch&) const = default;
};

// Whether a series of this many episodes (0: unknown) can be a film: AniList counts the shorts of an
// anthology, 3 for "Memories", 9 for "The Animatrix". A longer one is a series, and a name without an episode
// is then the one of its extras: "Fruits Basket (2019) [Interview]".
constexpr bool can_be_film(int episodes) {
  return episodes < 10;
}

// Whether the number of episodes of a series agrees with a name of this season: a film, or a special, is
// neither a season nor a fifth episode, and a name without a number is not an episode of a series.
bool episodes_agree(const AniListSeries& series, const EpisodeName& name, int season);

// Nothing when no candidate is the file's series. One for adults is never taken: the user has not confirmed
// it.
std::optional<SeriesMatch> match_series(const EpisodeName& name, std::span<const SeriesCandidate> candidates);

// The title of a file name up to its season or its subtitle, as titles are compared (lower case, without
// accents nor signs): "overlord" for "Overlord III", "kimetsu no yaiba" for "Kimetsu no Yaiba - Yuukaku-hen".
std::string story_title(std::string_view title);

}  // namespace kirari::app::play
