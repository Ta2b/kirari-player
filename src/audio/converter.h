// Conversion of decoded frames to the queue format, through libswresample.
//
// The input format can change mid-stream (rate, channels, sample type): the converter first returns what the
// old resampler was holding, then reconfigures, without a gap in media time.
#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string>

#include "audio/pcm.h"
#include "core/types.h"

struct AVFrame;
struct SwrContext;

namespace kirari::audio {

// AV_CH_* mask whose native order is the one SDL3 expects for this number of channels.
std::uint64_t sdl_channel_mask(int channels);

// Soft limiter: below the knee (0.8) the sample passes as is, beyond it tends toward ±1 without reaching it.
float soft_limit(float sample);

// A block already in a queue format, brought to another number of channels with the same mixing as decoding
// (libswresample, matrix not normalized): what a queue reopened on another device takes back.
std::expected<PcmBlock, Refusal> remix(const PcmBlock& block, int sample_rate, int channels);

class PcmConverter {
 public:
  explicit PcmConverter(PcmFormat output);
  PcmConverter(PcmConverter&&) noexcept;
  PcmConverter& operator=(PcmConverter&&) noexcept;
  ~PcmConverter();

  // pts_us: media time of frame's first frame; absent, the block follows the previous one.
  std::expected<PcmBlock, Refusal> convert(const AVFrame& frame, std::optional<std::int64_t> pts_us);
  // Returns the frames held by the resampler, at end of stream.
  PcmBlock drain();
  // Forgets all state, on seek.
  void reset();
  // Media seconds per second of the queue, from the next frame on: the device plays at the nominal rate
  // frames resampled for rate / speed.
  void set_speed(double speed);
  PcmFormat output() const { return output_; }

 private:
  struct SwrFree {
    void operator()(SwrContext* swr) const;
  };

  std::expected<void, Refusal> configure(const AVFrame& frame);
  int append(PcmBlock& block, const AVFrame* frame);

  PcmFormat output_;
  std::unique_ptr<SwrContext, SwrFree> swr_;
  std::string input_;  // format, rate and layout of the current input
  int rate_;           // resampler's output: the queue's rate divided by the speed
  int wanted_rate_;    // that of the next frame
  std::optional<std::int64_t> next_pts_us_;
  bool sought_ = false;   // reset since the last timestamp: an untimed frame has no place yet
  bool downmix_ = false;  // more input than output channels: soft limiter after mixing
};

}  // namespace kirari::audio
