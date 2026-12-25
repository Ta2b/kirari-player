// The progress sent to the lists (list_sync.h).
#include "app/play/session/list_sync.h"

#include <algorithm>
#include <format>

#include "app/play/system/json_scan.h"

namespace kirari::app::play {

bool episode_watched(std::int64_t position_us, std::int64_t duration_us, std::int64_t played_us) {
  return duration_us > 0 && position_us >= 0 &&
         static_cast<double>(position_us) >= kWatchedShare * static_cast<double>(duration_us) &&
         played_us >= std::min(kWatchedPlayedUs, duration_us / kWatchedPlayedPart);
}

std::optional<ListUpdate> list_update(int episode, const ListEntry& current, int episodes,
                                      bool numbering_known) {
  if (episode <= 0 || episode <= current.progress) return std::nullopt;
  if (episodes > 0 && episode > episodes) return std::nullopt;  // a numbering from another season
  const bool completed =
      episodes > 0 && episode == episodes && (numbering_known || episode == current.progress + 1);
  ListUpdate update{.progress = episode,
                    .completed = completed,
                    .rewatching = current.rewatching,
                    .rewatches = current.rewatches};
  if (current.rewatching && completed && update.rewatches) ++*update.rewatches;
  return update;
}

bool tracks_file(const FolderSeries& series, const EpisodeName& name) {
  if (series.name_title.empty()) return true;
  return same_series({.title = series.name_title, .season = series.name_season, .year = series.name_year},
                     name);
}

bool counts_in_list(const std::optional<EpisodePlace>& place) {
  return !place || (place->part == 0 && place->season != 0);
}

std::string anilist_progress_request(int media_id) {
  return std::format(
      R"({{"query":"query{{Media(id:{}){{episodes mediaListEntry{{progress status repeat}}}}}}"}})",
      media_id);
}

namespace {

int count_of(std::optional<double> value) {
  return value && *value >= 0.0 && *value < 1e6 ? static_cast<int>(*value) : 0;
}

// The number of rewatches, unknown when the answer leaves it out: a zero in its place would be written over
// the real one.
std::optional<int> rewatches_of(std::optional<double> value) {
  return value ? std::optional(count_of(value)) : std::nullopt;
}

}  // namespace

ListEntry anilist_entry(std::string_view answer) {
  return {.progress = count_of(json_number(answer, "progress")),
          .rewatching = json_string(answer, "status") == "REPEATING",
          .rewatches = rewatches_of(json_number(answer, "repeat")),
          .episodes = count_of(json_number(answer, "episodes"))};
}

std::string anilist_save_request(int media_id, const ListUpdate& update) {
  // A rewatch keeps REPEATING (CURRENT would end it); its last episode completes it, one rewatch more.
  const std::string_view status = update.completed    ? "COMPLETED"
                                  : update.rewatching ? "REPEATING"
                                                      : "CURRENT";
  const std::string repeat = update.rewatching && update.completed && update.rewatches
                                 ? std::format(",repeat:{}", *update.rewatches)
                                 : std::string();
  return std::format(
      R"({{"query":"mutation{{SaveMediaListEntry(mediaId:{},progress:{},status:{}{}){{progress status}}}}"}})",
      media_id, update.progress, status, repeat);
}

std::string mal_status_body(const ListUpdate& update) {
  // A MyAnimeList rewatch is "completed" with is_rewatching: its status is left as it is until its end.
  if (update.rewatching && !update.completed)
    return std::format("is_rewatching=true&num_watched_episodes={}", update.progress);
  if (update.rewatching) {
    const std::string count =
        update.rewatches ? std::format("num_times_rewatched={}&", *update.rewatches) : std::string();
    return std::format("status=completed&is_rewatching=false&{}num_watched_episodes={}", count,
                       update.progress);
  }
  return std::format("status={}&num_watched_episodes={}", update.completed ? "completed" : "watching",
                     update.progress);
}

ListEntry mal_entry(std::string_view answer) {
  // The answer says num_episodes_watched, the PATCH num_watched_episodes; the documentation does not show the
  // answer, both are read.
  auto watched = json_number(answer, "num_episodes_watched");
  if (!watched) watched = json_number(answer, "num_watched_episodes");
  return {.progress = count_of(watched),
          .rewatching = json_bool(answer, "is_rewatching").value_or(false),
          .rewatches = rewatches_of(json_number(answer, "num_times_rewatched")),
          .episodes = count_of(json_number(answer, "num_episodes"))};
}

}  // namespace kirari::app::play
