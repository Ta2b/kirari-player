// The question a dropped video puts to the disk (drop_check.h).
#include "app/play/player/drop_check.h"

#include <chrono>
#include <thread>
#include <utility>

#include "app/play/player/player_probe.h"
#include "app/play/ui/visible_error.h"
#include "core/log.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

namespace {

// Well under the bound of the whole question (kProbeLimit), which would refuse the dropped video.
constexpr std::chrono::milliseconds kCurrentFileLimit{2000};
constexpr std::chrono::milliseconds kWaitStep{10};
// The launches of one gesture come some tens of milliseconds apart; alone, a video's own opening hides this.
constexpr std::chrono::milliseconds kSettle{150};

}  // namespace

std::expected<bool, Refusal> replaces_video(const std::filesystem::path& video,
                                            const std::filesystem::path& current, const SameFile& same) {
  if (auto readable = check_video_path(video); !readable) return std::unexpected(std::move(readable.error()));
  // The dropped video's disk has just answered. The current one's may be the share that went silent, for
  // which the user drops another video: without an answer, that one plays.
  const auto found = run_pumped_for<bool>("current-video", kCurrentFileLimit, false,
                                          [video, current, same] { return same(video, current); });
  return !found.value_or(false);
}

void DropCheck::start(std::filesystem::path video, std::filesystem::path current) {
  task_.reset();
  video_ = std::move(video);
  current_ = std::move(current);
  ask_at_ = std::chrono::steady_clock::now() + kSettle;
}

std::optional<DropCheck::Answer> DropCheck::take() {
  if (!video_ || held_) return std::nullopt;
  std::optional<std::expected<bool, Refusal>> found;
  if (!task_) {
    if (std::chrono::steady_clock::now() < ask_at_) return std::nullopt;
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

std::optional<DropCheck::Answer> DropCheck::wait() {
  while (video_ && !held_) {
    if (auto answer = take()) return answer;
    pump_window_events();
    if (window_close_requested()) return std::nullopt;  // the event stays queued: the caller's loop reads it
    std::this_thread::sleep_for(kWaitStep);
  }
  return std::nullopt;
}

std::string held_drop_text(const DropCheck& check) {
  const std::filesystem::path* video = check.held_video();
  return video != nullptr ? i18n::tr_format("After the export: {}", core::to_utf8(video->filename()))
                          : std::string();
}

std::optional<std::filesystem::path> DropCheck::give_up() {
  task_.reset();
  return std::exchange(video_, std::nullopt);
}

i18n::Translated refused_drop_text(const std::filesystem::path& video, const Refusal& why) {
  return i18n::ui_tr_format("\"{}\" could not be opened: {}", core::to_utf8(video.filename()),
                            visible_error(why));
}

void keep_drop(Dropped drop, DropCheck& check, const std::filesystem::path& current,
               std::vector<Dropped>& waiting) {
  if (drop.kind == DropKind::Video) {
    check.start(std::move(drop.path), current);
    return;
  }
  log_channel("app")->info("file dropped during a preparation, taken when the video opens: {}",
                           core::to_utf8(drop.path.filename()));
  waiting.push_back(std::move(drop));
}

}  // namespace kirari::app::play
