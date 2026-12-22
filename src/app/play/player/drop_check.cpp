// The question a dropped video puts to the disk (drop_check.h).
#include "app/play/player/drop_check.h"

#include <utility>

#include "app/play/player/player_probe.h"
#include "app/play/session/resume.h"
#include "core/log.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

std::expected<bool, Refusal> replaces_video(const std::filesystem::path& video,
                                            const std::filesystem::path& current) {
  if (auto readable = check_video_path(video); !readable) return std::unexpected(std::move(readable.error()));
  return !same_video_file(video, current);
}

void DropCheck::start(std::filesystem::path video, std::filesystem::path current) {
  task_.reset();
  video_ = std::move(video);
  current_ = std::move(current);
}

std::optional<DropCheck::Answer> DropCheck::take() {
  if (!video_) return std::nullopt;
  std::optional<std::expected<bool, Refusal>> found;
  if (!task_) {
    auto started = PumpedTask<bool>::start(
        "dropped-video", true,
        [look = look_, video = *video_, current = current_] { return look(video, current); });
    if (started)
      task_ = std::move(*started);
    else
      found = std::unexpected(std::move(started.error()));
  }
  if (task_) found = task_->poll(kProbeLimit);
  if (!found) return std::nullopt;
  task_.reset();
  std::filesystem::path video = std::move(*video_);
  video_.reset();
  if (!*found) {
    log_channel("app")->warn("dropped video: {}", found->error().detail);
    return Answer{.video = std::move(video), .refused = std::move(found->error())};
  }
  if (**found) return Answer{.video = std::move(video)};
  // The current video, dropped or passed again (an impatient second double-click): reopening the chain, or
  // starting again a build of several minutes, would change nothing.
  log_channel("app")->info("dropped video already open, ignored: {}", core::to_utf8(video.filename()));
  return std::nullopt;
}

std::optional<std::filesystem::path> DropCheck::give_up() {
  task_.reset();
  return std::exchange(video_, std::nullopt);
}

}  // namespace kirari::app::play
