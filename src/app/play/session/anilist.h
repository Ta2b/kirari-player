// The series AniList (graphql.anilist.co) gives for a title: their names, which Discord shows
// (discord_presence.h), and their MyAnimeList identifiers, the key AniSkip and AnimeThemes expect (aniskip.h,
// animethemes.h). Only the title goes over the network.
#pragma once

#include <expected>
#include <optional>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include "app/play/system/web_query.h"
#include "core/types.h"

namespace kirari::app::play {

// A found series: its title as AniList shows it (romaji, "Sousou no Frieren"), and its MyAnimeList identifier
// when it has one.
struct AniListSeries {
  std::string title;
  std::optional<int> mal_id;
  int id = 0;          // on AniList: the tracking key (list_sync.h)
  int year = 0;        // the airing year; 0: unknown
  int episodes = 0;    // 0: unknown (ongoing series)
  std::string format;  // "TV", "MOVIE", "OVA"…; empty: unknown
  bool operator==(const AniListSeries&) const = default;
};

// The series of an answer about one; nothing if it has none.
std::optional<AniListSeries> anilist_series(std::string_view answer);

// A series of a search, with all that tells whether it is the one searched for (series_match.h).
struct SeriesCandidate {
  AniListSeries series;
  std::vector<std::string> titles;    // romaji, English and native, without the missing ones
  std::vector<std::string> synonyms;  // looser: a season, a franchise, another language
  bool adult = false;
  bool operator==(const SeriesCandidate&) const = default;
};

// The series of a search, the closest first (at most kCandidates): enough to choose the right season. None
// for an unknown title; a refusal if the question could not be asked (no network, AniList down).
inline constexpr int kCandidates = 6;
std::string anilist_candidates_request(std::string_view search);
std::vector<SeriesCandidate> anilist_candidates(std::string_view answer);
std::expected<std::vector<SeriesCandidate>, Refusal> ask_candidates(std::string_view search,
                                                                    const WebQueries& web,
                                                                    const std::stop_token& stop);

// A 404 from AniList, AniSkip or AnimeThemes: "unknown", not an outage.
bool unknown_answer(const Refusal& refusal);

}  // namespace kirari::app::play
