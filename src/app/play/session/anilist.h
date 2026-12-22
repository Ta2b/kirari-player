// A series requested from AniList (graphql.anilist.co) by its title: its name, which Discord shows
// (discord_presence.h), and its MyAnimeList identifier, the key AniSkip and AnimeThemes expect (aniskip.h,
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

// The JSON body of the AniList search for an anime by its title.
std::string anilist_request(std::string_view search);
// A found series: its title as AniList shows it (romaji, "Sousou no Frieren"), and its MyAnimeList identifier
// when it has one.
struct AniListSeries {
  std::string title;
  std::optional<int> mal_id;
  int id = 0;        // on AniList: the tracking key (list_sync.h)
  int year = 0;      // the airing year; 0: unknown
  int episodes = 0;  // 0: unknown (ongoing series)
  bool operator==(const AniListSeries&) const = default;
};

// The series of AniList's answer; nothing if the answer has none (unknown title).
std::optional<AniListSeries> anilist_series(std::string_view answer);

// The series of a search, the closest first (at most kCandidates): enough to choose the right season.
inline constexpr int kCandidates = 6;
std::string anilist_candidates_request(std::string_view search);
std::vector<AniListSeries> anilist_candidates(std::string_view answer);
std::expected<std::vector<AniListSeries>, Refusal> ask_candidates(std::string_view search,
                                                                  const WebQueries& web,
                                                                  const std::stop_token& stop);

// The question itself: nothing for an unknown title; a refusal if it could not be asked (no network, AniList
// down).
std::expected<std::optional<AniListSeries>, Refusal> ask_series(std::string_view search,
                                                                const std::stop_token& stop);

// A 404 from AniList, AniSkip or AnimeThemes: "unknown", not an outage.
bool unknown_answer(const Refusal& refusal);

}  // namespace kirari::app::play
