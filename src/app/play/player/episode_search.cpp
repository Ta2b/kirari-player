// The step to a neighbouring episode (episode_search.h).
#include "app/play/player/episode_search.h"

#include "app/play/player/opened_together.h"

namespace kirari::app::play {

EpisodeSearch::EpisodeSearch()
    : EpisodeSearch(
          [](const std::filesystem::path& file) { return episodes_beside(file, opened_with(file)); }) {}

const EpisodesBeside* EpisodeSearch::follow(const std::filesystem::path& file) {
  return question_.follow({.file = file, .received = videos_received()});
}

std::optional<EpisodeSearch::Step> EpisodeSearch::take_step(const std::filesystem::path& file) {
  if (!step_) return std::nullopt;
  const int direction = *step_;
  const EpisodesBeside* beside = follow(file);
  if (beside == nullptr && !question_.silent()) return std::nullopt;
  Step landed{.direction = direction, .answered = beside != nullptr};
  step_.reset();
  if (beside != nullptr) landed.file = direction > 0 ? beside->next : beside->previous;
  return landed;
}

}  // namespace kirari::app::play
