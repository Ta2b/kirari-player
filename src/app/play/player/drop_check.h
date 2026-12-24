// A video dropped on the window, or forwarded by another launch, while a video plays or prepares: whether it
// takes the place of the current one is asked to the disk on a thread, bounded. A share that no longer
// answers (disks asleep, machine off) would otherwise hold the picture, the keys and the close button.
#pragma once

#include <chrono>
#include <expected>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "app/play/i18n/i18n.h"
#include "app/play/player/pumped_task.h"
#include "app/play/session/input.h"
#include "app/play/session/resume.h"
#include "core/types.h"

namespace kirari::app::play {

// On the calling thread: true if video plays in place of current, false if it is the same file (same);
// refused when it is missing or a folder (check_video_path).
using SameFile =
    std::function<bool(const std::filesystem::path& video, const std::filesystem::path& current)>;
std::expected<bool, Refusal> replaces_video(const std::filesystem::path& video,
                                            const std::filesystem::path& current,
                                            const SameFile& same = same_video_file);

class DropCheck {
 public:
  struct Answer {
    std::filesystem::path video;
    std::optional<Refusal> refused;  // why it cannot be opened; nothing: it plays in place of the current one
  };
  using Look = std::function<std::expected<bool, Refusal>(const std::filesystem::path& video,
                                                          const std::filesystem::path& current)>;
  DropCheck()
      : DropCheck([](const std::filesystem::path& video, const std::filesystem::path& current) {
          return replaces_video(video, current);
        }) {}
  explicit DropCheck(Look look) : look_(std::move(look)) {}  // the question to the disk, for the tests

  // The last dropped video is the one that counts, asked about once kSettle has passed without another: a
  // season opened at once (opened_together.h) is a single question.
  void start(std::filesystem::path video, std::filesystem::path current);
  // Once per round of the loop, never waits: the answer of the disk, once. Nothing until it comes, nor for
  // the current video, which goes on.
  std::optional<Answer> take();
  bool pending() const { return video_.has_value(); }
  // An export runs, and its engines' preparation reads take() too: a dropped video waits for its end, take()
  // gives nothing until released, and wait() then follows the question to its end, the window pumped.
  void hold(bool held) { held_ = held; }
  std::optional<Answer> wait();
  // The video that waits for the end of the export; null when none does.
  const std::filesystem::path* held_video() const { return held_ && video_ ? &*video_ : nullptr; }
  // The current video ends before the answer: the dropped one, to open without it (the probe is bounded too).
  std::optional<std::filesystem::path> give_up();

 private:
  Look look_;
  std::optional<std::filesystem::path> video_;
  std::filesystem::path current_;
  std::optional<PumpedTask<bool>> task_;
  std::chrono::steady_clock::time_point ask_at_;
  bool held_ = false;
};

// What the screen says of a video that waits for the end of the export; empty when none does.
std::string held_drop_text(const DropCheck& check);
// What the screen says of a dropped video that cannot be opened.
i18n::Translated refused_drop_text(const std::filesystem::path& video, const Refusal& why);

// A file dropped while the chain prepares: a video goes to check, which asks the disk about it; the rest
// waits for the chain, which takes it as during playback (take_drop), message included.
void keep_drop(Dropped drop, DropCheck& check, const std::filesystem::path& current,
               std::vector<Dropped>& waiting);

}  // namespace kirari::app::play
