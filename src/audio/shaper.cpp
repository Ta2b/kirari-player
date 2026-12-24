// Last stage before the hardware (shaper.h): gain ramp, fades, soft limiter.
#include "audio/shaper.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>

#include "audio/converter.h"

namespace kirari::audio {

namespace {

constexpr float kNightThresholdDb = -24.0F;
constexpr float kNightRatio = 3.0F;
constexpr float kNightMakeupDb = 9.0F;
constexpr float kNightAttackMs = 10.0F;
constexpr float kNightReleaseMs = 250.0F;

// The coefficient of an exponential follower that reaches 63% of the target in ms milliseconds.
float follow(float ms, int sample_rate) {
  return 1.0F - std::exp(-1000.0F / (ms * static_cast<float>(sample_rate)));
}

}  // namespace

float night_gain(float envelope) {
  constexpr float kSilence = 1e-6F;
  const float level_db = 20.0F * std::log10(std::max(envelope, kSilence));
  const float over = std::max(0.0F, level_db - kNightThresholdDb);
  const float reduction_db = over - (over / kNightRatio);
  return std::pow(10.0F, (kNightMakeupDb - reduction_db) / 20.0F);
}

// The sound a flush cut, in the middle of its wave: its last frame falls to zero over the ramp, under what
// comes next.
void OutputShaper::add_tail(std::span<float> samples, std::size_t channels, std::size_t ramp) {
  const std::size_t kept = std::min(channels, kMaxChannels);
  for (std::size_t frame = 0; frame < samples.size() / channels && tail_left_ > 0; ++frame) {
    --tail_left_;
    const float left = static_cast<float>(tail_left_) / static_cast<float>(ramp);
    for (std::size_t channel = 0; channel < kept; ++channel)
      samples[(frame * channels) + channel] += tail_[channel] * left;
  }
}

void OutputShaper::process(std::span<float> samples, const Pass& pass) {
  if (pass.channels <= 0 || pass.sample_rate <= 0) return;
  const auto channels = static_cast<std::size_t>(pass.channels);
  const std::size_t frames = samples.size() / channels;
  if (frames == 0) return;
  const auto ramp = static_cast<std::size_t>(std::max(1, pass.sample_rate * kRampMs / 1000));
  shape(samples, pass, ramp);
  if (pass.cut) {
    tail_ = last_;
    tail_left_ = ramp;
  }
  if (tail_left_ > 0) add_tail(samples, channels, ramp);
  if (pass.fade_out) {
    // At the end of the buffer: the device stops there, and the resume starts again at the next frame.
    const std::size_t fall = std::min(frames, ramp);
    for (std::size_t left = 0; left < fall; ++left) {
      for (std::size_t channel = 0; channel < channels; ++channel)
        samples[((frames - 1 - left) * channels) + channel] *=
            static_cast<float>(left) / static_cast<float>(fall);
    }
  }
  const std::size_t kept = std::min(channels, kMaxChannels);
  std::ranges::copy(samples.subspan((frames - 1) * channels, kept), last_.begin());
}

// Gain, night mode, fade-in and limiter.
void OutputShaper::shape(std::span<float> samples, const Pass& pass, std::size_t ramp) {
  const auto channels = static_cast<std::size_t>(pass.channels);
  const std::size_t frames = samples.size() / channels;
  // Nothing has been heard yet: a ramp from 1 would let a muted sound through for its duration.
  if (!started_) {
    started_ = true;
    applied_ = target_ = pass.gain;
    ramp_done_ = ramp;
  }
  // A new target starts from the reached gain, not from the old target; a requested fade starts over.
  if (pass.gain != target_) {
    ramp_from_ = applied_;
    target_ = pass.gain;
    ramp_done_ = 0;
  }
  if (pass.fade_in) {
    fading_ = true;
    fade_done_ = 0;
  }
  const bool ramping = ramp_done_ < ramp && applied_ != target_;
  const bool limit = pass.force_limit || pass.night || pass.gain > 1.0F || applied_ > 1.0F;
  // The common case: gain 1 settled, nothing to do.
  if (!limit && !fading_ && !ramping && target_ == 1.0F && applied_ == 1.0F) return;
  const float attack = follow(kNightAttackMs, pass.sample_rate);
  const float release = follow(kNightReleaseMs, pass.sample_rate);
  for (std::size_t frame = 0; frame < frames; ++frame) {
    float night = 1.0F;
    if (pass.night) {
      float peak = 0.0F;
      for (std::size_t channel = 0; channel < channels; ++channel)
        peak = std::max(peak, std::abs(samples[(frame * channels) + channel]));
      envelope_ += (peak - envelope_) * (peak > envelope_ ? attack : release);
      night = night_gain(envelope_);
    }
    float gain = target_;
    if (ramp_done_ < ramp) {
      ++ramp_done_;
      gain = ramp_done_ == ramp ? target_
                                : ramp_from_ + ((target_ - ramp_from_) * static_cast<float>(ramp_done_) /
                                                static_cast<float>(ramp));
    }
    float fade = 1.0F;
    if (fading_) {
      fade = static_cast<float>(fade_done_ + 1) / static_cast<float>(ramp);
      if (++fade_done_ >= ramp) fading_ = false;
    }
    applied_ = gain;
    for (std::size_t channel = 0; channel < channels; ++channel) {
      float& sample = samples[(frame * channels) + channel];
      sample *= gain * fade * night;
      if (limit) sample = soft_limit(sample);
    }
  }
}

}  // namespace kirari::audio
