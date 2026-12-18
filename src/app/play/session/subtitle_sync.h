// Aligning an external subtitle on the video's audio (the first wish of the "one feature for 2026" thread on
// r/Stremio): the speech of the whole episode (audio/speech.h) against the file's lines
// (audio/subtitle_offset.h, ffsubsync's method). Requested from the menu, done in the background by
// SubtitleSyncJob while playback continues; the offset found becomes the subtitle delay, which can be undone.
// Nothing leaves the machine.
#pragma once

#include <expected>
#include <filesystem>
#include <mutex>
#include <optional>
#include <stop_token>
#include <thread>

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

// An alignment in the background, one at a time; the player reads the result in its round (finished).
class SubtitleSyncJob {
 public:
  SubtitleSyncJob() = default;
  SubtitleSyncJob(const SubtitleSyncJob&) = delete;
  SubtitleSyncJob& operator=(const SubtitleSyncJob&) = delete;

  // Starts the alignment; an alignment in progress is stopped and replaced.
  void start(std::filesystem::path video, std::filesystem::path subtitles);
  void cancel();
  bool running() const;
  // The result once finished, returned only once.
  std::optional<std::expected<audio::OffsetFound, Refusal>> finished();

 private:
  mutable std::mutex mutex_;
  std::optional<std::expected<audio::OffsetFound, Refusal>> done_;
  bool running_ = false;
  std::jthread worker_;  // last: stopped and joined before the rest
};

}  // namespace kirari::app::play
