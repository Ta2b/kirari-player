// Last stage before the hardware: ramped gain, soft limiter, fades.
//
// Set in SDL's postmix callback, on the device thread, so without lock or allocation. The gain changes
// through a kRampMs ramp instead of a step, except the first one, which nothing precedes; a sound that
// restarts (resume, flush, new queue) fades in, one that stops (pause, flush) falls to zero; beyond 100%
// gain, or when SDL must mix the queue down to fewer channels, converter.h's soft limiter rounds the peaks
// instead of clipping them. Night mode (Audio setting) tightens the dynamics, like VLC's compressor or mpv's
// acompressor tuned for night: threshold −24 dBFS, ratio 3:1, attack 10 ms, release 250 ms, +9 dB makeup.
#pragma once

#include <array>
#include <cstddef>
#include <span>

namespace kirari::audio {

// Ramp duration, in milliseconds.
inline constexpr int kRampMs = 10;

class OutputShaper {
 public:
  struct Pass {
    int channels = 2;
    int sample_rate = 48'000;
    float gain = 1.0F;         // the target
    bool fade_in = false;      // this buffer is the first of a sound that restarts
    bool fade_out = false;     // this buffer is the last before a pause: it ends at zero
    bool cut = false;          // the queue was dropped since the last buffer: what was heard falls to zero
    bool force_limit = false;  // limit even under a gain of 1
    bool night = false;        // night mode: compressor before the gain (louder voices, lower bursts)
  };

  // Processes interleaved float32 frames, in place. A ramp or fade longer than the buffer continues in the
  // next one: the position in the ramp is kept, nothing starts again from the target.
  void process(std::span<float> samples, const Pass& pass);
  float applied_gain() const { return applied_; }

  // The most channels SDL gives a device.
  static constexpr std::size_t kMaxChannels = 8;

 private:
  void shape(std::span<float> samples, const Pass& pass, std::size_t ramp);
  void add_tail(std::span<float> samples, std::size_t channels, std::size_t ramp);

  bool started_ = false;       // the first buffer takes its gain at once
  float applied_ = 1.0F;       // the gain of the last processed frame
  float target_ = 1.0F;        // the target of the current ramp
  float ramp_from_ = 1.0F;     // where it started from
  std::size_t ramp_done_ = 0;  // frames of the gain ramp already done
  std::size_t fade_done_ = 0;  // frames of the fade-in already done
  bool fading_ = false;
  std::array<float, kMaxChannels> last_{};  // the last processed frame
  std::array<float, kMaxChannels> tail_{};  // the frame a flush cut the sound at
  std::size_t tail_left_ = 0;               // frames it still has to fall to zero
  float envelope_ = 0.0F;  // the level followed by the night mode compressor, peak of the channels
};

// Whether SDL's mix from the queue to the device can go beyond full scale: only when it sums channels into
// fewer. A mono queue on a stereo device is duplicated at unity gain: limiting it would only distort the
// peaks between the knee and 1.
constexpr bool mix_may_clip(int queue_channels, int device_channels) {
  return queue_channels > device_channels;
}

// The night mode compressor's gain for a followed level (peak, from 0 to 1): above the threshold the dynamics
// are divided by the ratio, then a makeup gain raises the whole. Exposed for the tests.
float night_gain(float envelope);

}  // namespace kirari::audio
