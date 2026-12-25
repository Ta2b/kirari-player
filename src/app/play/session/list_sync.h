// The progress sent to the AniList and MyAnimeList lists (settings off by default): an episode counts as
// watched at 85 % of its length (the ending theme and the preview come after), once per episode, and only if
// some of it was played: a click near the end to find a scene again is not an episode watched. The list only
// moves forward, so such a mistake could only be undone on the site. A rewatched episode does not move back a
// series that is already further. Here the rules and the messages, without network; the series comes from the
// confirmed folder (series_folders.h).
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "app/play/session/episode_name.h"
#include "app/play/session/series_folders.h"

namespace kirari::app::play {

inline constexpr double kWatchedShare = 0.85;
// The playback an episode needs (played_time.h), or a tenth of it below 20 minutes: less than what follows
// kWatchedShare, so an episode resumed before that point and played to its end always counts. Resumed just
// before it and left at the ending theme, it may not: the next episode then brings the list up to date, and
// the last one of a series has to be played again.
inline constexpr std::int64_t kWatchedPlayedUs = 120'000'000;
inline constexpr std::int64_t kWatchedPlayedPart = 10;

// The episode is watched at this position, played_us of it having been played (unknown duration: never).
bool episode_watched(std::int64_t position_us, std::int64_t duration_us, std::int64_t played_us);

// The user's entry for the series, as the list holds it before the send, and what the service says of the
// series.
struct ListEntry {
  int progress = 0;         // episodes watched; 0 without an entry
  bool rewatching = false;  // AniList REPEATING, MyAnimeList is_rewatching
  // AniList repeat, MyAnimeList num_times_rewatched; nothing when the answer does not say it.
  std::optional<int> rewatches = std::nullopt;
  // Of the series; 0: not announced. Asked at each send: a series confirmed at its first episodes often
  // learns its number of episodes later.
  int episodes = 0;
  bool operator==(const ListEntry&) const = default;
};

struct ListUpdate {
  int progress = 0;         // episodes watched
  bool completed = false;   // the last episode of the series: the series becomes "completed"
  bool rewatching = false;  // a rewatch stays one, and its end counts one more rewatch
  std::optional<int> rewatches = std::nullopt;  // written when a rewatch is completed, if it is known
  bool operator==(const ListUpdate&) const = default;
};

// What to write after watching episode, the list being at current; nothing if it is already that far.
// episodes: the number of episodes of the series (0: unknown, never "completed"). numbering_known: the place
// of episode in the series is sure (list_numbering.h). Without it, a last episode reached by a jump does not
// complete the series: it may be the first one of a sequel numbered on.
std::optional<ListUpdate> list_update(int episode, const ListEntry& current, int episodes,
                                      bool numbering_known = false);

// The folder's series follows this file: the name read when the series was confirmed is of the same series
// (same_series, episode_name.h). A series kept before that was noted (no title) follows every file of its
// folder, as it did. Another anime in the same folder is not sent to the confirmed series.
bool tracks_file(const FolderSeries& series, const EpisodeName& name);

// The number of the name counts in the list: a part ("12.5", a recap) is not its episode 12, nor a special
// ("S00E02") its episode 2.
bool counts_in_list(const std::optional<EpisodePlace>& place);

// --- AniList (GraphQL, user's token) ---

// The user's entry on this series; nothing in the answer: not in their list yet.
std::string anilist_progress_request(int media_id);
ListEntry anilist_entry(std::string_view answer);
std::string anilist_save_request(int media_id, const ListUpdate& update);

// --- MyAnimeList (API v2, user's token) ---

// The body of PATCH /v2/anime/{id}/my_list_status, as application/x-www-form-urlencoded.
std::string mal_status_body(const ListUpdate& update);
// The fields to ask for, percent-encoded braces included: my_list_status alone leaves num_times_rewatched out
// (https://myanimelist.net/apiconfig/references/api/v2, "Common status": the API does not return every field
// by default).
inline constexpr std::string_view kMalEntryFields =
    "num_episodes,my_list_status%7Bstatus,num_episodes_watched,is_rewatching,num_times_rewatched%7D";
// my_list_status from the answer of GET /v2/anime/{id}?fields=<kMalEntryFields>; empty without an entry.
ListEntry mal_entry(std::string_view answer);

}  // namespace kirari::app::play
