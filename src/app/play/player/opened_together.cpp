// The videos of one gesture (opened_together.h).
#include "app/play/player/opened_together.h"

#include <algorithm>
#include <mutex>

#include "app/play/session/episodes.h"
#include "core/log.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

std::optional<std::filesystem::path> OpenedTogether::opens(const std::filesystem::path& video,
                                                           std::uint64_t at_ns) {
  // Another folder's video would not follow on its own.
  const bool together =
      !first_.empty() && at_ns <= last_ns_ + kTogetherNs && video.parent_path() == first_.parent_path();
  last_ns_ = std::max(last_ns_, at_ns);
  if (!together) videos_.clear();
  if (!std::ranges::contains(videos_, video)) videos_.push_back(video);
  if (videos_.size() > kReadTogether) videos_.erase(videos_.begin() + (videos_.front() == first_ ? 1 : 0));
  std::filesystem::path first = first_to_play(videos_);
  // The first one again opens: DropCheck knows whether it plays already.
  if (together && first == first_ && video != first_) {
    log_channel("app")->info("{} opened together with {}, which comes first: it will follow",
                             core::to_utf8(video.filename()), core::to_utf8(first_.filename()));
    return std::nullopt;
  }
  first_ = std::move(first);
  return first_;
}

std::optional<std::filesystem::path> opens_now(const std::filesystem::path& video, std::uint64_t at_ns) {
  static std::mutex mutex;
  static OpenedTogether together;
  const std::scoped_lock lock(mutex);
  return together.opens(video, at_ns);
}

}  // namespace kirari::app::play
