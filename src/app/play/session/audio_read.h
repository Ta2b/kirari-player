// A file's audio read apart from playback, in mono 8 kHz: a demuxer and a decoder of its own, on the first
// decodable audio track. To compare episodes (theme_search.h) and to align subtitles on speech
// (subtitle_sync.h). Nothing touches the playback in progress; reading the file holds back (ReadPace) so as
// not to take the disk from it.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <functional>
#include <span>
#include <stop_token>
#include <vector>

#include "core/types.h"
#include "media/demuxer.h"
#include "media/track.h"

namespace kirari::app::play {

// The reading follows the video: at full pace (kFastBytesPerSecond) as long as playback skips nothing, or is
// paused; held back to kReadBytesPerSecond for kSlowUs after each skipped or missed frame. The thread is a
// background one (thread_role.h: background I/O under Windows and Linux). A Blu-ray remux at 40 Mb/s makes it
// read nearly 3 GB for eleven minutes of audio, skipped video tracks included. Komi-san 01 (opening at 17 min
// 30): 52 s at 24 MiB/s, 12 s at 128, 4 s without a cap.
inline constexpr std::int64_t kFastBytesPerSecond = 256LL << 20;  // an SSD keeps most of it for the video
inline constexpr std::int64_t kReadBytesPerSecond = 24LL << 20;   // held back, after a skipped frame
inline constexpr std::int64_t kSlowUs = 10'000'000;               // how long the restraint lasts

// A reading's pace: full_rate, or kReadBytesPerSecond for kSlowUs when late (the playback's count of skipped
// or missed frames, FrameStats) goes up; late can be null.
class ReadPace {
 public:
  ReadPace(const media::Demuxer& demuxer, const std::atomic<std::int64_t>* late,
           std::int64_t full_rate = kFastBytesPerSecond);
  // Waits as needed before the next packet; false if a stop is requested.
  bool wait(const std::stop_token& stop);

 private:
  using Clock = std::chrono::steady_clock;
  void restart();

  const media::Demuxer& demuxer_;
  const std::atomic<std::int64_t>* late_;
  std::int64_t full_rate_;
  std::int64_t seen_ = 0;
  Clock::time_point start_;
  std::int64_t start_bytes_ = 0;
  Clock::time_point slow_until_;  // held back until then
  bool slow_ = false;
};

struct OpenedAudio {
  media::Demuxer demuxer;
  media::TrackInfo track;
};

// The file opened on its first decodable audio track, the only one read, of the picture's program if the file
// has several (media::tracks_to_choose). The calling thread goes to the background.
std::expected<OpenedAudio, Refusal> open_audio(const std::filesystem::path& file,
                                               const std::stop_token& stop);

// The mono 8 kHz (audio::kFingerprintRate) of the track from from_us to to_us, at most, handed piece by piece
// to each; pace: null to read without holding back. Refusal: track without a decoder, seek refused, faulty
// read, Cancelled.
std::expected<void, Refusal> decode_each(media::Demuxer& demuxer, const media::TrackInfo& track,
                                         std::int64_t from_us, std::int64_t to_us,
                                         const std::stop_token& stop,
                                         const std::function<void(std::span<const float>)>& each,
                                         ReadPace* pace = nullptr);

// The same mono, kept whole.
std::expected<std::vector<float>, Refusal> decode_span(media::Demuxer& demuxer, const media::TrackInfo& track,
                                                       std::int64_t from_us, std::int64_t to_us,
                                                       const std::stop_token& stop, ReadPace* pace = nullptr);

}  // namespace kirari::app::play
