// The step to a neighbouring episode (episode_search.h).
#include "app/play/player/episode_search.h"

namespace kirari::app::play {

std::optional<EpisodeSearch::Step> EpisodeSearch::take_step(const std::filesystem::path& file) {
  if (!step_) return std::nullopt;
  const EpisodesBeside* beside = question_.follow(file);
  if (beside == nullptr && !question_.silent()) return std::nullopt;
  Step landed{.direction = *step_, .answered = beside != nullptr};
  step_.reset();
  if (beside != nullptr) landed.file = landed.direction > 0 ? beside->next : beside->previous;
  return landed;
}

}  // namespace kirari::app::play
