// Conversion of decoded frames to the queue format (converter.h), through libswresample; soft limiter and
// SDL3 channel layout.
#include "audio/converter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <format>
#include <memory>
#include <vector>

extern "C" {
#include <libavutil/channel_layout.h>
#include <libavutil/common.h>
#include <libavutil/frame.h>
#include <libavutil/opt.h>
#include <libavutil/samplefmt.h>
#include <libswresample/swresample.h>
}

#include "av/av_error.h"
#include "core/types.h"

namespace kirari::audio {

using av::av_error_text;
namespace {

constexpr std::int64_t kMicroseconds = 1'000'000;

// Input layout: the frame's, or the default layout if the order is unknown.
AVChannelLayout input_layout(const AVFrame& frame) {
  AVChannelLayout layout{};
  if (frame.ch_layout.order == AV_CHANNEL_ORDER_UNSPEC) {
    av_channel_layout_default(&layout, frame.ch_layout.nb_channels);
  } else {
    av_channel_layout_copy(&layout, &frame.ch_layout);
  }
  return layout;
}

// Two frames with the same description go through the same resampler.
std::string describe(const AVFrame& frame) {
  AVChannelLayout layout = input_layout(frame);
  std::array<char, 128> text{};
  av_channel_layout_describe(&layout, text.data(), text.size());
  av_channel_layout_uninit(&layout);
  const char* format = av_get_sample_fmt_name(static_cast<AVSampleFormat>(frame.format));
  return std::format("{} {} Hz {}", format != nullptr ? format : "?", frame.sample_rate, text.data());
}

}  // namespace

// Below the knee, the sample passes as is; beyond, it tends toward 1 without ever reaching it, with a
// continuous slope at the knee: the peaks of a 5.1 to stereo mix are rounded instead of clipped.
float soft_limit(float sample) {
  constexpr float kKnee = 0.8F;
  const float size = std::abs(sample);
  if (size <= kKnee) return sample;
  const float limited = kKnee + ((1.0F - kKnee) * std::tanh((size - kKnee) / (1.0F - kKnee)));
  return std::copysign(limited, sample);
}

// 5.1 is laid out as FL FR FC LFE SL SR: SDL3 accepts SL SR as BL BR, and most 5.1 sources are "5.1(side)",
// which thus pass without remixing.
std::uint64_t sdl_channel_mask(int channels) {
  switch (channels) {
    case 1:
      return AV_CH_LAYOUT_MONO;
    case 2:
      return AV_CH_LAYOUT_STEREO;  // FL FR
    case 3:
      return AV_CH_LAYOUT_2POINT1;  // FL FR LFE
    case 4:
      return AV_CH_LAYOUT_QUAD;  // FL FR BL BR
    case 5:
      return AV_CH_LAYOUT_2POINT1 | AV_CH_BACK_LEFT | AV_CH_BACK_RIGHT;  // FL FR LFE BL BR
    case 6:
      return AV_CH_LAYOUT_5POINT1;  // FL FR FC LFE SL SR
    case 7:
      return AV_CH_LAYOUT_6POINT1;  // FL FR FC LFE BC SL SR
    case 8:
      return AV_CH_LAYOUT_7POINT1;  // FL FR FC LFE BL BR SL SR
    default:
      return 0;
  }
}

void PcmConverter::SwrFree::operator()(SwrContext* swr) const {
  swr_free(&swr);
}

PcmConverter::PcmConverter(PcmFormat output)
    : output_(output), rate_(output.sample_rate), wanted_rate_(output.sample_rate) {}
PcmConverter::PcmConverter(PcmConverter&&) noexcept = default;
PcmConverter& PcmConverter::operator=(PcmConverter&&) noexcept = default;
PcmConverter::~PcmConverter() = default;

std::expected<PcmBlock, Refusal> PcmConverter::convert(const AVFrame& frame,
                                                       std::optional<std::int64_t> pts_us) {
  PcmBlock block{.channels = output_.channels};
  // After a seek, an untimed first frame would be dated at 0 and make the audio clock jump to the start of
  // the file: it is left out until a timed one places the stream. At the very start, 0 is its place.
  if (pts_us) sought_ = false;
  if (!pts_us && !next_pts_us_ && sought_) return block;
  if (const std::string input = describe(frame); input != input_ || wanted_rate_ != rate_) {
    block = drain();  // the tail of the old format or speed goes before the new one
    rate_ = wanted_rate_;
    if (auto configured = configure(frame); !configured) return std::unexpected(configured.error());
    input_ = input;
  }
  if (block.frames() == 0) {
    // The first frame returned precedes the input by what the resampler still holds.
    const std::int64_t held_us = swr_get_delay(swr_.get(), kMicroseconds);
    block.pts_us = pts_us ? *pts_us - held_us : next_pts_us_.value_or(0);
  }
  if (const int error = append(block, &frame); error < 0) {
    return refuse(RefusalCode::AudioDecodeFailed, std::format("swr_convert: {}", av_error_text(error)));
  }
  next_pts_us_ = av_sat_add64(block.pts_us, frames_to_us(block.frames(), rate_));
  return block;
}

void PcmConverter::set_speed(double speed) {
  wanted_rate_ = static_cast<int>(std::lround(output_.sample_rate / speed));
}

PcmBlock PcmConverter::drain() {
  PcmBlock block{.pts_us = next_pts_us_.value_or(0), .channels = output_.channels};
  if (!swr_) return block;
  append(block, nullptr);
  next_pts_us_ = av_sat_add64(block.pts_us, frames_to_us(block.frames(), rate_));
  return block;
}

void PcmConverter::reset() {
  swr_.reset();
  input_.clear();
  next_pts_us_.reset();
  sought_ = true;
}

std::expected<void, Refusal> PcmConverter::configure(const AVFrame& frame) {
  if (frame.ch_layout.nb_channels < 1 || !source_rate_accepted(frame.sample_rate)) {
    swr_.reset();  // drained: the next frame configures it again
    input_.clear();
    return refuse(RefusalCode::AudioDecodeFailed,
                  std::format("audio frame that cannot be converted: {} channels at {} Hz",
                              frame.ch_layout.nb_channels, frame.sample_rate));
  }
  AVChannelLayout in_layout = input_layout(frame);
  const bool mono = in_layout.nb_channels == 1 &&
                    av_channel_layout_channel_from_index(&in_layout, 0) == AV_CHAN_FRONT_CENTER;
  AVChannelLayout out_layout{};
  av_channel_layout_from_mask(&out_layout, sdl_channel_mask(output_.channels));
  SwrContext* swr = nullptr;
  int error = swr_alloc_set_opts2(&swr, &out_layout, AV_SAMPLE_FMT_FLT, rate_, &in_layout,
                                  static_cast<AVSampleFormat>(frame.format), frame.sample_rate, 0, nullptr);
  av_channel_layout_uninit(&in_layout);
  av_channel_layout_uninit(&out_layout);
  swr_.reset(swr);
  // A downmix (5.1 to stereo) keeps libswresample's levels (center and surround at −3 dB), without
  // normalizing the matrix, which would put dialogue at −10.7 dB (like mpv, audio-normalize-downmix=no). What
  // exceeds the threshold goes through append's soft limiter, instead of SDL's clipping.
  downmix_ = frame.ch_layout.nb_channels > output_.channels;
  if (error >= 0 && mono && output_.channels == 2) {
    // A mono track plays at its level on both speakers, as SDL plays a mono queue; libswresample's own matrix
    // puts it at −3 dB.
    constexpr std::array<double, 2> kBothSpeakers{1.0, 1.0};
    error = swr_set_matrix(swr_.get(), kBothSpeakers.data(), 1);
  }
  if (error >= 0) error = swr_init(swr_.get());
  if (error < 0) {
    swr_.reset();
    input_.clear();
    return refuse(RefusalCode::AudioDecodeFailed,
                  std::format("libswresample refuses \"{}\": {}", describe(frame), av_error_text(error)));
  }
  return {};
}

// Appends frame's conversion to the block, or the resampler's tail if frame is null. Returns libswresample's
// error code, negative on failure.
int PcmConverter::append(PcmBlock& block, const AVFrame* frame) {
  const int in_frames = frame != nullptr ? frame->nb_samples : 0;
  const int capacity = swr_get_out_samples(swr_.get(), in_frames);
  if (capacity <= 0) return capacity;
  const std::size_t start = block.samples.size();
  const auto channels = static_cast<std::size_t>(output_.channels);
  block.samples.resize(start + static_cast<std::size_t>(capacity) * channels);
  std::array<std::uint8_t*, 1> out{reinterpret_cast<std::uint8_t*>(block.samples.data() + start)};
  const std::uint8_t* const* in = frame != nullptr ? frame->extended_data : nullptr;
  const int converted = swr_convert(swr_.get(), out.data(), capacity, in, in_frames);
  block.samples.resize(start + static_cast<std::size_t>(std::max(converted, 0)) * channels);
  // A NaN or an infinity from a damaged stream would reach the hardware as a loud click, and break the
  // ordering the speech detector sorts with: silence instead.
  const bool downmix = downmix_;
  std::for_each(block.samples.begin() + static_cast<std::ptrdiff_t>(start), block.samples.end(),
                [downmix](float& sample) {
                  if (!std::isfinite(sample)) sample = 0.0F;
                  if (downmix) sample = soft_limit(sample);
                });
  return converted;
}

// --- Remixing a queued block ---

std::expected<PcmBlock, Refusal> remix(const PcmBlock& block, int sample_rate, int channels) {
  if (block.channels == channels) return block;
  if (block.frames() == 0) return PcmBlock{.pts_us = block.pts_us, .channels = channels};
  struct FrameFree {
    void operator()(AVFrame* frame) const { av_frame_free(&frame); }
  };
  const std::unique_ptr<AVFrame, FrameFree> frame(av_frame_alloc());
  if (!frame) return refuse(RefusalCode::AudioDecodeFailed, "av_frame_alloc");
  frame->format = AV_SAMPLE_FMT_FLT;
  frame->sample_rate = sample_rate;
  frame->nb_samples = static_cast<int>(block.frames());
  av_channel_layout_from_mask(&frame->ch_layout, sdl_channel_mask(block.channels));
  // Read only: libswresample does not write its input.
  frame->data[0] = reinterpret_cast<std::uint8_t*>(const_cast<float*>(block.samples.data()));
  frame->extended_data = frame->data;
  PcmConverter converter({.sample_rate = sample_rate, .channels = channels});
  auto out = converter.convert(*frame, block.pts_us);
  frame->data[0] = nullptr;
  if (!out) return out;
  const PcmBlock tail = converter.drain();
  out->samples.insert(out->samples.end(), tail.samples.begin(), tail.samples.end());
  out->pts_us = block.pts_us;
  return out;
}

}  // namespace kirari::audio
