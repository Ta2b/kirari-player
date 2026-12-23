// The last stage before the hardware: ramps, fade, soft limiter.
#include "audio/shaper.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include <catch2/catch_test_macros.hpp>

using namespace kirari::audio;

namespace {

std::vector<float> sine(int frames, int channels, float amplitude) {
  std::vector<float> out(static_cast<std::size_t>(frames * channels));
  for (int frame = 0; frame < frames; ++frame) {
    const float value = amplitude * std::sin(static_cast<float>(frame) * 0.05F);
    for (int channel = 0; channel < channels; ++channel)
      out[static_cast<std::size_t>((frame * channels) + channel)] = value;
  }
  return out;
}

float peak(const std::vector<float>& samples) {
  float result = 0.0F;
  for (const float sample : samples) result = std::max(result, std::abs(sample));
  return result;
}

// A sound already playing at gain 1.
void settle(OutputShaper& shaper) {
  std::vector<float> samples(2, 0.5F);
  shaper.process(samples, {});
}

}  // namespace

TEST_CASE("OutputShaper: gain 1 settled, the buffer goes through as is", "[audio][shaper]") {
  OutputShaper shaper;
  std::vector<float> samples = sine(1'024, 2, 0.95F);
  const std::vector<float> before = samples;
  shaper.process(samples, {});
  CHECK(samples == before);
}

TEST_CASE("OutputShaper: above 100%, the peaks are rounded, never clipped", "[audio][shaper]") {
  OutputShaper shaper;
  std::vector<float> samples = sine(4'800, 2, 0.9F);  // peaks at 0.9
  shaper.process(samples, {.gain = 1.5F});
  CHECK(peak(samples) < 1.0F);
  CHECK(peak(samples) > 0.9F);
  // No plateau: hard clipping would keep dozens of samples at exactly 1.
  const auto flat =
      std::count_if(samples.begin(), samples.end(), [](float s) { return std::abs(s) >= 0.9999F; });
  CHECK(flat == 0);
  // The following gain keeps the limiter: the rise has not finished being applied without it.
  std::vector<float> next = sine(4'800, 2, 0.9F);
  shaper.process(next, {.gain = 1.5F});
  CHECK(peak(next) < 1.0F);
}

TEST_CASE("OutputShaper: the first buffer starts at the requested gain", "[audio][shaper]") {
  OutputShaper muted;
  std::vector<float> samples(1'024 * 2, 0.7F);
  muted.process(samples, {.gain = 0.0F, .fade_in = true});
  CHECK(peak(samples) == 0.0F);

  OutputShaper low;
  samples.assign(1'024 * 2, 0.7F);
  low.process(samples, {.gain = 0.1F, .fade_in = true});
  CHECK(peak(samples) < 0.0701F);
  // The rest changes by a ramp, from there.
  samples.assign(1'024 * 2, 0.7F);
  low.process(samples, {.gain = 1.0F});
  CHECK(samples[0] < 0.08F);
  CHECK(samples.back() == 0.7F);
}

TEST_CASE("OutputShaper: a changing gain rises by a ramp, not by a step", "[audio][shaper]") {
  OutputShaper shaper;
  settle(shaper);
  std::vector<float> samples(4'800 * 2, 0.5F);
  shaper.process(samples, {.gain = 0.0F});  // sound cut
  // 10 ms at 48 kHz: 480 frames of ramp, then silence.
  CHECK(samples[0] > 0.49F * (1.0F - 1.0F / 480.0F));  // the first frame is almost intact
  CHECK(samples[2 * 240] < 0.3F);
  CHECK(samples[2 * 240] > 0.2F);
  CHECK(samples[2 * 480] == 0.0F);
  CHECK(samples[2 * 4'000] == 0.0F);
  for (std::size_t i = 2; i < 2 * 480; i += 2) CHECK(samples[i] <= samples[i - 2]);  // decreasing
  CHECK(shaper.applied_gain() == 0.0F);
}

TEST_CASE("OutputShaper: a sound that starts again fades in", "[audio][shaper]") {
  OutputShaper shaper;
  std::vector<float> samples(4'800 * 2, 0.5F);
  shaper.process(samples, {.fade_in = true});
  CHECK(samples[0] < 0.01F);
  CHECK(samples[2 * 240] > 0.2F);
  CHECK(samples[2 * 240] < 0.3F);
  CHECK(samples[2 * 480] == 0.5F);
  CHECK(samples[2 * 4'000] == 0.5F);
}

TEST_CASE("OutputShaper: only a mix down to fewer channels can clip", "[audio][shaper]") {
  // A mono queue on a stereo device: SDL duplicates at unity gain, the peaks under 1 stay exact.
  CHECK_FALSE(mix_may_clip(1, 2));
  CHECK_FALSE(mix_may_clip(2, 2));
  CHECK_FALSE(mix_may_clip(2, 6));
  CHECK(mix_may_clip(6, 2));
  CHECK(mix_may_clip(2, 1));
}

TEST_CASE("OutputShaper: a mix down to fewer channels is limited even at gain 1", "[audio][shaper]") {
  OutputShaper shaper;
  std::vector<float> samples = sine(4'800, 2, 1.4F);  // peaks of a 5.1 to stereo mix, beyond 1
  shaper.process(samples, {.force_limit = true});
  CHECK(peak(samples) < 1.0F);
}

TEST_CASE("OutputShaper: an empty or inconsistent request touches nothing", "[audio][shaper]") {
  OutputShaper shaper;
  std::vector<float> samples = sine(100, 2, 1.0F);
  const std::vector<float> before = samples;
  shaper.process(samples, {.channels = 0});
  shaper.process(samples, {.sample_rate = 0});
  CHECK(samples == before);
}

// A buffer shorter than the ramp (5 ms at 48 kHz) does not shorten it, the ramp continues in the next one.
TEST_CASE("OutputShaper: the gain ramp continues from a short buffer to the next", "[audio][shaper]") {
  OutputShaper shaper;
  settle(shaper);
  constexpr std::size_t kFrames = 240;  // 5 ms
  float previous = 1.0F;
  float worst = 0.0F;
  for (int buffer = 0; buffer < 4; ++buffer) {
    std::vector<float> samples(kFrames, 1.0F);
    shaper.process(samples, {.channels = 1, .gain = 0.5F});
    for (const float value : samples) {
      worst = std::max(worst, std::abs(value - previous));
      previous = value;
    }
  }
  CHECK(worst < 0.005F);
  CHECK(previous == 0.5F);
  CHECK(shaper.applied_gain() == 0.5F);
}

TEST_CASE("OutputShaper: the fade-in continues from a short buffer to the next", "[audio][shaper]") {
  OutputShaper shaper;
  std::vector<float> first(240, 1.0F);
  std::vector<float> second(240, 1.0F);
  std::vector<float> third(240, 1.0F);
  shaper.process(first, {.channels = 1, .fade_in = true});
  shaper.process(second, {.channels = 1});
  shaper.process(third, {.channels = 1});
  CHECK(first.back() < 0.51F);
  CHECK(second.front() > first.back());  // no step toward 1.0
  CHECK(second.front() - first.back() < 0.005F);
  CHECK(second.back() == 1.0F);
  CHECK(third.front() == 1.0F);
}

// The buffer that ends before a pause: nothing is heard after it, so nothing may be left at its end; what
// precedes the fade stays exact, since the resume does not play it again.
TEST_CASE("OutputShaper: the last buffer before a pause fades out at its very end", "[audio][shaper]") {
  OutputShaper shaper;
  settle(shaper);
  std::vector<float> samples(1'024 * 2, 0.5F);
  shaper.process(samples, {.fade_out = true});
  CHECK(samples[2 * (1'024 - 480) - 1] == 0.5F);
  for (std::size_t i = 2 * (1'024 - 480); i < samples.size(); i += 2) CHECK(samples[i] <= samples[i - 2]);
  CHECK(samples[2 * (1'024 - 240)] > 0.2F);
  CHECK(samples.back() == 0.0F);

  // Shorter than the ramp: the whole buffer fades.
  std::vector<float> brief(240 * 2, 0.5F);
  shaper.process(brief, {.fade_out = true});
  CHECK(brief.front() > 0.49F);
  CHECK(brief.back() == 0.0F);
}

// A seek drops the queue in the middle of the wave: the last sample heard falls to zero instead of
// disappearing, under the silence or the sound that comes next.
TEST_CASE("OutputShaper: a sound cut by a flush falls to zero through a ramp", "[audio][shaper]") {
  OutputShaper shaper;
  std::vector<float> heard{0.1F, 0.1F, 0.5F, -0.4F};
  shaper.process(heard, {});
  std::vector<float> first(240 * 2, 0.0F);
  std::vector<float> second(480 * 2, 0.0F);
  shaper.process(first, {.cut = true});
  shaper.process(second, {});
  CHECK(first[0] > 0.49F);
  CHECK(first[1] < -0.39F);
  CHECK(std::abs(second[0] - first[2 * 239]) < 0.005F);  // the ramp goes on from one buffer to the next
  CHECK(second[2 * 240] == 0.0F);
  CHECK(second.back() == 0.0F);

  std::vector<float> after(2, 0.0F);  // nothing was heard before this one: nothing to bring down
  shaper.process(after, {.cut = true});
  CHECK(after == std::vector<float>{0.0F, 0.0F});
}

TEST_CASE("night mode: the quiet passages rise, the loud ones stay below 1", "[shaper]") {
  // The compressor's gain alone: +9 dB under the threshold, less above, never more than the makeup.
  CHECK(night_gain(0.01F) > 2.7F);
  CHECK(night_gain(0.01F) < 2.9F);
  CHECK(night_gain(1.0F) < 0.6F);
  CHECK(night_gain(0.5F) < night_gain(0.05F));

  constexpr int kRate = 48'000;
  OutputShaper quiet_shaper;
  std::vector<float> quiet = sine(kRate, 2, 0.02F);
  quiet_shaper.process(quiet, {.channels = 2, .sample_rate = kRate, .night = true});
  CHECK(peak(quiet) > 0.05F);  // a weak voice, about ×2.8

  OutputShaper loud_shaper;
  std::vector<float> loud = sine(kRate, 2, 0.9F);
  loud_shaper.process(loud, {.channels = 2, .sample_rate = kRate, .night = true});
  // Past the attack, the loud peak is lowered; the soft limiter lets nothing exceed 1.
  const std::vector<float> settled(loud.begin() + kRate, loud.end());
  CHECK(peak(settled) < 0.9F);
  CHECK(peak(loud) <= 1.0F);
}
