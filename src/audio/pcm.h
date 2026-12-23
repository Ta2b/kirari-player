// Decoded samples: interleaved float32, in the device queue's format. Ranges of the audio settings: a value
// out of range is refused, never corrected.
#pragma once

#include <cstdint>
#include <expected>
#include <iterator>
#include <vector>

#include "core/types.h"

namespace kirari::audio {

namespace limits {
// SDL3 places 1 to 8 channels, in its documented order.
inline constexpr int kMinChannels = 1;
inline constexpr int kMaxChannels = 8;
inline constexpr int kMinSampleRate = 8'000;
inline constexpr int kMaxSampleRate = 384'000;
// What a file may announce, wider than any recording: a rate of a few hertz, converted to the device's, turns
// a packet of a few kilobytes into gigabytes.
inline constexpr int kMinSourceRate = 1'000;
inline constexpr int kMaxSourceRate = 768'000;
inline constexpr float kMinVolume = 0.0F;
inline constexpr float kMaxVolume = 2.0F;
inline constexpr std::int64_t kMaxDelayUs = 10'000'000;  // audio delay, in both directions
// Drift correction when the screen is master: the largest speed alignment (core::pacing::kMaxSpeedChange,
// 0.125%, like mpv's video-sync-max-audio-change), plus 0.05% for the sound card clock's own deviation from
// the host (commonly 20 to 100 ppm). Right at the alignment's limit, the integral would saturate and audio
// would realign abruptly every few tens of minutes. The decoding takes the alignment itself
// (AudioPlayer::follow_speed): the ratio only meets it on the sound queued before it changed. The link
// between the two is checked where both modules meet (app/play/player/pipeline.cpp).
inline constexpr double kMaxSpeedChangeCovered = 0.00125;
inline constexpr double kMaxDriftCorrection = kMaxSpeedChangeCovered + 0.0005;
}  // namespace limits

// Queue format: interleaved float32, channels in SDL3's order.
struct PcmFormat {
  int sample_rate = 48'000;
  int channels = 2;
  friend bool operator==(const PcmFormat&, const PcmFormat&) = default;
};

// The format as is if it is within bounds, a FieldOutOfRange refusal otherwise.
std::expected<PcmFormat, Refusal> checked(PcmFormat format);

// Whether a file's rate can be converted (limits::kMinSourceRate).
constexpr bool source_rate_accepted(int sample_rate) {
  return sample_rate >= limits::kMinSourceRate && sample_rate <= limits::kMaxSourceRate;
}

// Conversions between frames and microseconds, rounded to nearest.
std::int64_t frames_to_us(std::int64_t frames, int sample_rate);
std::int64_t us_to_frames(std::int64_t us, int sample_rate);

// A block of samples and the media time of its first frame.
struct PcmBlock {
  std::int64_t pts_us = 0;
  int channels = 2;
  std::vector<float> samples;  // frames × channels, interleaved

  std::int64_t frames() const { return channels > 0 ? std::ssize(samples) / channels : 0; }
  // Removes the first n frames (all if n exceeds); media time advances by as much.
  void drop_front(std::int64_t n, int sample_rate);
  // Removes the frames before media_us, whatever the gap (exact seek, realignment).
  void drop_before(std::int64_t media_us, int sample_rate);
};

}  // namespace kirari::audio
