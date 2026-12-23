// Audio output: the device queue (SDL3), and the media time of what is heard.
//
// Played position = frames pushed - frames still queued - device buffer, translated into media time by the
// Timeline, plus the audio delay. The output keeps a copy of the audio not yet consumed: a realignment takes
// it back (take_back) instead of losing it. Owned by the audio thread, which alone calls it; only the
// callback set by on_demand runs on the device thread.
#pragma once

#include <cstdint>
#include <deque>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "audio/pcm.h"
#include "audio/sink.h"
#include "audio/timeline.h"
#include "core/types.h"

namespace kirari::audio {

class AudioOutput {
 public:
  explicit AudioOutput(std::unique_ptr<AudioSink> sink);
  // Default output device, opened paused.
  static std::expected<std::unique_ptr<AudioOutput>, Refusal> open_sdl(const OutputRequest& request = {});

  PcmFormat format() const { return format_; }
  // False: no output opened, the queue is dormant; reopen_default() wakes it.
  bool ready() const { return sink_->ready(); }
  bool on_fallback() const { return sink_->on_fallback(); }

  // Pushes interleaved frames whose first one has media time pts_us.
  std::expected<void, Refusal> push(std::int64_t pts_us, std::span<const float> samples);
  // Pushes a silence. pts_us: it fills a gap in the timestamps and carries its media time; absent, it is an
  // alignment silence, without media time.
  std::expected<void, Refusal> push_silence(std::int64_t frames, std::optional<std::int64_t> pts_us = {});
  std::int64_t pushed_frames() const { return sink_->pushed_frames(); }
  std::int64_t queued_us() const;
  std::int64_t latency_us() const;
  DeviceReading reading() const { return sink_->reading(); }
  // Media time heard at the time of the reading, delay included; absent if what is heard precedes the last
  // flush or is only an alignment silence.
  std::optional<std::int64_t> position(const DeviceReading& reading);

  void pause();
  void resume();
  bool paused() const { return paused_; }
  // Paused: the device goes back to the system, the queue waits as it is; resume() takes it back (sink.h).
  void release() { sink_->release(); }
  // The system's default output changed under the queue (sink.h).
  bool moved() const { return sink_->moved(); }
  std::expected<void, Refusal> set_volume(float gain);  // from 0 to 2
  float volume() const { return sink_->gain(); }
  // Audio delay: > 0, the sound is heard later than the image.
  std::expected<void, Refusal> set_delay(std::int64_t delay_us);
  std::int64_t delay_us() const { return delay_us_; }
  // Queue playback speed, within limits::kMaxDriftCorrection of 1 (screen master).
  std::expected<void, Refusal> set_ratio(double ratio);
  double ratio() const { return ratio_; }
  // Empties the queue on seek; what was queued will never be heard.
  void clear();
  // Empties the queue and returns the audio it had not yet consumed, to push again.
  std::vector<PcmBlock> take_back();
  void on_demand(std::function<void(const DeviceReading&)> callback);
  void on_removed(std::function<void()> callback) { sink_->on_removed(std::move(callback)); }
  // Device removed: the emptied queue returns what was not yet heard, then reopens on the system's default
  // output, paused.
  std::expected<std::vector<PcmBlock>, Refusal> reopen_default();
  // The chosen device is back: same contract, on it rather than on the default output. Refused: the sound is
  // not on the default output, or the device is not there; nothing has moved.
  std::expected<std::vector<PcmBlock>, Refusal> reopen_chosen();
  void on_returned(std::function<void()> callback) { sink_->on_returned(std::move(callback)); }
  // The device under the queue has other channels: same contract as reopen_chosen(), on this same device.
  std::expected<std::vector<PcmBlock>, Refusal> reopen_in_place();
  void on_reformatted(std::function<void()> callback) { sink_->on_reformatted(std::move(callback)); }

 private:
  // Copy of a pushed block, from queue index start.
  struct Unplayed {
    std::int64_t start = 0;
    PcmBlock block;
  };
  void forget_consumed(std::int64_t consumed);
  using Reopening = std::expected<void, Refusal> (AudioSink::*)();
  // lost: the current device no longer plays; otherwise a refusal leaves the current sound intact.
  std::expected<std::vector<PcmBlock>, Refusal> reopen(Reopening reopening, bool lost);

  std::unique_ptr<AudioSink> sink_;
  PcmFormat format_;
  Timeline timeline_;
  std::deque<Unplayed> unplayed_;
  std::int64_t delay_us_ = 0;
  double ratio_ = 1.0;
  bool paused_ = true;
};

}  // namespace kirari::audio
