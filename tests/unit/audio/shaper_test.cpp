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

}  // namespace

TEST_CASE("OutputShaper : gain 1 établi, le tampon passe tel quel", "[audio][shaper]") {
  OutputShaper shaper;
  std::vector<float> samples = sine(1'024, 2, 0.95F);
  const std::vector<float> before = samples;
  shaper.process(samples, {});
  CHECK(samples == before);
}

TEST_CASE("OutputShaper : au-dessus de 100 %, les crêtes sont arrondies, jamais écrêtées",
          "[audio][shaper]") {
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

TEST_CASE("OutputShaper : un gain qui change monte par une rampe, pas par une marche", "[audio][shaper]") {
  OutputShaper shaper;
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

TEST_CASE("OutputShaper : un son qui repart entre en fondu", "[audio][shaper]") {
  OutputShaper shaper;
  std::vector<float> samples(4'800 * 2, 0.5F);
  shaper.process(samples, {.fade_in = true});
  CHECK(samples[0] < 0.01F);
  CHECK(samples[2 * 240] > 0.2F);
  CHECK(samples[2 * 240] < 0.3F);
  CHECK(samples[2 * 480] == 0.5F);
  CHECK(samples[2 * 4'000] == 0.5F);
}

TEST_CASE("OutputShaper : un mixage vers un autre nombre de canaux se limite même à gain 1",
          "[audio][shaper]") {
  OutputShaper shaper;
  std::vector<float> samples = sine(4'800, 2, 1.4F);  // peaks of a 5.1 to stereo mix, beyond 1
  shaper.process(samples, {.force_limit = true});
  CHECK(peak(samples) < 1.0F);
}

TEST_CASE("OutputShaper : une demande vide ou incohérente ne touche à rien", "[audio][shaper]") {
  OutputShaper shaper;
  std::vector<float> samples = sine(100, 2, 1.0F);
  const std::vector<float> before = samples;
  shaper.process(samples, {.channels = 0});
  shaper.process(samples, {.sample_rate = 0});
  CHECK(samples == before);
}

// A buffer shorter than the ramp (5 ms at 48 kHz) does not shorten it, the ramp continues in the next one.
TEST_CASE("OutputShaper : la rampe de gain continue d'un tampon court au suivant", "[audio][shaper]") {
  OutputShaper shaper;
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

TEST_CASE("OutputShaper : le fondu d'entrée continue d'un tampon court au suivant", "[audio][shaper]") {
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

TEST_CASE("mode nuit : les passages faibles montent, les forts restent sous 1", "[shaper]") {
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
