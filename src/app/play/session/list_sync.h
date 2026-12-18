// The progress sent to the AniList and MyAnimeList lists (settings off by default): an episode counts as
// watched at 85 % of its length (the ending theme and the preview come after), once per episode. The list
// only moves forward: a rewatched episode does not move back a series that is already further. Here the rules
// and the messages, without network; the series comes from the confirmed folder (series_folders.h).
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace kirari::app::play {

inline constexpr double kWatchedShare = 0.85;

// The episode is watched at this position (unknown duration: never).
bool episode_watched(std::int64_t position_us, std::int64_t duration_us);

struct ListUpdate {
  int progress = 0;        // episodes watched
  bool completed = false;  // the last episode of the series: the series becomes "completed"
  bool operator==(const ListUpdate&) const = default;
};

// What to write after watching episode, the list being at current; nothing if it is already that far.
// episodes: the number of episodes of the series (0: unknown, never "completed").
std::optional<ListUpdate> list_update(int episode, int current, int episodes);

// --- AniList (GraphQL, user's token) ---

// The user's progress on this series; nothing in the answer: not in their list yet (0).
std::string anilist_progress_request(int media_id);
int anilist_progress(std::string_view answer);
std::string anilist_save_request(int media_id, const ListUpdate& update);

// --- MyAnimeList (API v2, user's token) ---

// The body of PATCH /v2/anime/{id}/my_list_status, as application/x-www-form-urlencoded.
std::string mal_status_body(const ListUpdate& update);
// num_watched_episodes from the answer of GET /v2/anime/{id}?fields=my_list_status; 0 without an entry.
int mal_progress(std::string_view answer);

}  // namespace kirari::app::play
