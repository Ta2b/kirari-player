// La progression envoyée aux listes (list_sync.h).
#include "app/play/session/list_sync.h"

#include <format>

#include "app/play/system/json_scan.h"

namespace kirari::app::play {

bool episode_watched(std::int64_t position_us, std::int64_t duration_us) {
  return duration_us > 0 && position_us >= 0 &&
         static_cast<double>(position_us) >= kWatchedShare * static_cast<double>(duration_us);
}

std::optional<ListUpdate> list_update(int episode, int current, int episodes) {
  if (episode <= 0 || episode <= current) return std::nullopt;
  if (episodes > 0 && episode > episodes) return std::nullopt;  // une numérotation d'une autre saison
  return ListUpdate{.progress = episode, .completed = episodes > 0 && episode == episodes};
}

std::string anilist_progress_request(int media_id) {
  return std::format(R"({{"query":"query{{Media(id:{}){{mediaListEntry{{progress}}}}}}"}})", media_id);
}

int anilist_progress(std::string_view answer) {
  const auto progress = json_number(answer, "progress");
  return progress && *progress >= 0.0 && *progress < 1e6 ? static_cast<int>(*progress) : 0;
}

std::string anilist_save_request(int media_id, const ListUpdate& update) {
  return std::format(
      R"({{"query":"mutation{{SaveMediaListEntry(mediaId:{},progress:{},status:{}){{progress status}}}}"}})",
      media_id, update.progress, update.completed ? "COMPLETED" : "CURRENT");
}

std::string mal_status_body(const ListUpdate& update) {
  return std::format("status={}&num_watched_episodes={}", update.completed ? "completed" : "watching",
                     update.progress);
}

int mal_progress(std::string_view answer) {
  // La réponse dit num_episodes_watched, le PATCH num_watched_episodes ; la documentation ne montre pas la
  // réponse, les deux sont lus.
  auto watched = json_number(answer, "num_episodes_watched");
  if (!watched) watched = json_number(answer, "num_watched_episodes");
  return watched && *watched >= 0.0 && *watched < 1e6 ? static_cast<int>(*watched) : 0;
}

}  // namespace kirari::app::play
