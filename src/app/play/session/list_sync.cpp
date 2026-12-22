// The progress sent to the lists (list_sync.h).
#include "app/play/session/list_sync.h"

#include <format>

#include "app/play/system/json_scan.h"
#include "core/text.h"

namespace kirari::app::play {

bool episode_watched(std::int64_t position_us, std::int64_t duration_us) {
  return duration_us > 0 && position_us >= 0 &&
         static_cast<double>(position_us) >= kWatchedShare * static_cast<double>(duration_us);
}

std::optional<ListUpdate> list_update(int episode, const ListEntry& current, int episodes) {
  if (episode <= 0 || episode <= current.progress) return std::nullopt;
  if (episodes > 0 && episode > episodes) return std::nullopt;  // a numbering from another season
  const bool completed = episodes > 0 && episode == episodes;
  return ListUpdate{.progress = episode,
                    .completed = completed,
                    .rewatching = current.rewatching,
                    .rewatches = current.rewatching && completed ? current.rewatches + 1 : current.rewatches};
}

bool tracks_file(const FolderSeries& series, const EpisodeName& name) {
  if (series.name_title.empty()) return true;
  return series.name_season == name.season && core::iequal(series.name_title, name.title);
}

std::string anilist_progress_request(int media_id) {
  return std::format(R"({{"query":"query{{Media(id:{}){{mediaListEntry{{progress status repeat}}}}}}"}})",
                     media_id);
}

namespace {

int count_of(std::optional<double> value) {
  return value && *value >= 0.0 && *value < 1e6 ? static_cast<int>(*value) : 0;
}

}  // namespace

ListEntry anilist_entry(std::string_view answer) {
  return {.progress = count_of(json_number(answer, "progress")),
          .rewatching = json_string(answer, "status") == "REPEATING",
          .rewatches = count_of(json_number(answer, "repeat"))};
}

std::string anilist_save_request(int media_id, const ListUpdate& update) {
  // A rewatch keeps REPEATING (CURRENT would end it); its last episode completes it, one rewatch more.
  const std::string_view status = update.completed    ? "COMPLETED"
                                  : update.rewatching ? "REPEATING"
                                                      : "CURRENT";
  const std::string repeat =
      update.rewatching && update.completed ? std::format(",repeat:{}", update.rewatches) : std::string();
  return std::format(
      R"({{"query":"mutation{{SaveMediaListEntry(mediaId:{},progress:{},status:{}{}){{progress status}}}}"}})",
      media_id, update.progress, status, repeat);
}

std::string mal_status_body(const ListUpdate& update) {
  // A MyAnimeList rewatch is "completed" with is_rewatching: its status is left as it is until its end.
  if (update.rewatching && !update.completed)
    return std::format("is_rewatching=true&num_watched_episodes={}", update.progress);
  if (update.rewatching)
    return std::format("status=completed&is_rewatching=false&num_times_rewatched={}&num_watched_episodes={}",
                       update.rewatches, update.progress);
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
          .rewatches = count_of(json_number(answer, "num_times_rewatched"))};
}

}  // namespace kirari::app::play
