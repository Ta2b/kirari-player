// Aligning an external subtitle on the audio (subtitle_sync.h).
#include "app/play/session/subtitle_sync.h"

#include <vector>

#include "app/play/session/audio_read.h"
#include "app/play/system/background_thread.h"
#include "audio/fingerprint.h"
#include "audio/speech.h"
#include "core/log.h"
#include "core/utf8_path.h"
#include "subs/ass_library.h"
#include "subs/subtitle_track.h"

namespace kirari::app::play {

// decode_each gives the fingerprint's mono rate; the speech detector reads it as is.
static_assert(audio::kSpeechRate == audio::kFingerprintRate, "decode_each feeds SpeechDetector at its rate");

std::expected<audio::OffsetFound, Refusal> sync_to_audio(const std::filesystem::path& video,
                                                         const std::filesystem::path& subtitles,
                                                         const std::stop_token& stop) {
  auto library = subs::AssLibrary::create();
  if (!library) return std::unexpected(std::move(library.error()));
  auto track = subs::SubtitleTrack::load(*library, subtitles);
  if (!track) return std::unexpected(std::move(track.error()));
  std::vector<audio::CueSpan> cues;
  for (const subs::SubtitleTrack::EventSpan& span : track->event_spans())
    cues.push_back({.start_us = span.start_us, .end_us = span.end_us});
  if (cues.empty()) return refuse(RefusalCode::TrackUnavailable, "subtitles without a line");
  auto opened = open_audio(video, stop);
  if (!opened) return std::unexpected(std::move(opened.error()));
  const std::int64_t duration = opened->demuxer.duration_us();
  if (duration <= 0) return refuse(RefusalCode::SeekFailed, "video duration unknown");
  audio::SpeechDetector detector;
  // The whole episode, at the pace that leaves the disk to playback (audio_read.h).
  ReadPace pace(opened->demuxer, nullptr);
  auto read = decode_each(
      opened->demuxer, opened->track, 0, duration, stop,
      [&](std::span<const float> samples) { detector.feed(samples); }, &pace);
  if (!read) return std::unexpected(std::move(read.error()));
  const auto found = audio::best_offset(detector.finish(), cues, kSyncMaxShiftUs, stop);
  if (stop.stop_requested()) return refuse(RefusalCode::Cancelled, "sync stopped");
  if (!found)
    return refuse(RefusalCode::TrackUnavailable,
                  "uncertain sync: lines scattered at random come close to it");
  return *found;
}

// --- In the background ---

void SubtitleSyncJob::start(std::filesystem::path video, std::filesystem::path subtitles) {
  cancel();
  {
    const std::scoped_lock lock(mutex_);
    done_.reset();
    running_ = true;
  }
  worker_ = background_thread(
      "subtitle-sync",
      [this, video = std::move(video), subtitles = std::move(subtitles)](const std::stop_token& stop) {
        auto result = sync_to_audio(video, subtitles, stop);
        if (result)
          log_channel("app")->info("subtitles synced to the audio: {:+.2f} s (sharp at {:.2f})",
                                   static_cast<double>(result->offset_us) / 1e6, result->strength);
        else
          log_channel("app")->warn("subtitle sync ({}): {}", core::to_utf8(subtitles.filename()),
                                   result.error().detail);
        const std::scoped_lock lock(mutex_);
        if (stop.stop_requested()) return;
        done_ = std::move(result);
        running_ = false;
      });
  if (!worker_.joinable()) {
    const std::scoped_lock lock(mutex_);
    running_ = false;
  }
}

void SubtitleSyncJob::cancel() {
  if (worker_.joinable()) {
    worker_.request_stop();
    worker_.join();
  }
  const std::scoped_lock lock(mutex_);
  running_ = false;
}

bool SubtitleSyncJob::running() const {
  const std::scoped_lock lock(mutex_);
  return running_;
}

std::optional<std::expected<audio::OffsetFound, Refusal>> SubtitleSyncJob::finished() {
  const std::scoped_lock lock(mutex_);
  return std::exchange(done_, std::nullopt);
}

}  // namespace kirari::app::play
