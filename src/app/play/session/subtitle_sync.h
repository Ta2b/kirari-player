// Aligning an external subtitle on the video's audio: the speech of the whole episode (audio/speech.h)
// against the file's lines (audio/subtitle_offset.h, ffsubsync's method). Requested from the menu, done in
// the background by SubtitleSyncJob while playback continues; the offset found becomes the subtitle delay,
// which can be undone. Nothing leaves the machine.
#pragma once

#include <expected>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <thread>
#include <utility>

#include "app/play/player/pumped_task.h"
#include "audio/subtitle_offset.h"
#include "core/types.h"

namespace kirari::app::play {

// The largest offset searched: that of the subtitle delay (limits::kSubtitleDelayMs).
inline constexpr std::int64_t kSyncMaxShiftUs = 30'000'000;

// The offset that aligns subtitles on video's speech. Refusal: video without audio, unreadable or empty
// subtitle file, unclear alignment (TrackUnavailable), Cancelled.
std::expected<audio::OffsetFound, Refusal> sync_to_audio(const std::filesystem::path& video,
                                                         const std::filesystem::path& subtitles,
                                                         const std::stop_token& stop);

// An alignment in the background, one at a time; the player reads the result in its round (finished). Its
// thread only touches a state it shares: a read stuck on a silent share is left to its fate
// (stop_or_abandon) instead of freezing the window that closes the menu or changes the subtitles.
class SubtitleSyncJob {
 public:
  using Work = std::function<std::expected<audio::OffsetFound, Refusal>(
      const std::filesystem::path& video, const std::filesystem::path& subtitles,
      const std::stop_token& stop)>;
  SubtitleSyncJob() : SubtitleSyncJob(&sync_to_audio) {}
  explicit SubtitleSyncJob(Work work) : work_(std::move(work)) {}  // exposed for the tests
  ~SubtitleSyncJob() { cancel(); }
  SubtitleSyncJob(const SubtitleSyncJob&) = delete;
  SubtitleSyncJob& operator=(const SubtitleSyncJob&) = delete;

  // Starts the alignment; an alignment in progress is stopped and replaced.
  void start(std::filesystem::path video, std::filesystem::path subtitles);
  void cancel();
  bool running() const;
  // The result once finished, returned only once.
  std::optional<std::expected<audio::OffsetFound, Refusal>> finished();

 private:
  struct Shared {
    std::mutex mutex;
    std::optional<std::expected<audio::OffsetFound, Refusal>> done;
    bool running = false;
  };

  Work work_;
  std::shared_ptr<Shared> shared_ = std::make_shared<Shared>();  // the last alignment's own
  std::jthread worker_;
  ExitFlag exited_;
};

}  // namespace kirari::app::play
