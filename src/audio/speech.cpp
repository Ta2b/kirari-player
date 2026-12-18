// The voice score (speech.h). Robert Bristow-Johnson's band-pass filters ("Audio EQ Cookbook"), second order,
// 0 dB peak gain; modulation by the difference of two moving averages. Windows taken in the prototype on
// Sintel: the best ROC area among 30 to 160 ms, 100 to 1,000 ms.
#include "audio/speech.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>

namespace kirari::audio {
namespace {

constexpr float kLowestHz = 150.0F;
constexpr float kHighestHz = 3'800.0F;
constexpr std::size_t kSyllableFast = 3;   // frames: 30 ms, under a phoneme
constexpr std::size_t kSyllableSlow = 16;  // 160 ms: the duration of a syllable
constexpr std::size_t kSpeechWindow = 40;  // 400 ms: a few syllables, the score of a passage
constexpr double kEnergyFloor = 1e-9;      // the log of digital silence stays finite

// The centered moving average of width values (fewer at the edge).
std::vector<float> box(std::span<const float> v, std::size_t width) {
  std::vector<double> sum(v.size() + 1, 0.0);
  for (std::size_t i = 0; i < v.size(); ++i) sum[i + 1] = sum[i] + v[i];
  std::vector<float> out(v.size());
  const std::size_t before = width / 2;
  const std::size_t after = width - 1 - before;
  for (std::size_t i = 0; i < v.size(); ++i) {
    const std::size_t from = i >= before ? i - before : 0;
    const std::size_t to = std::min(v.size(), i + after + 1);
    out[i] = static_cast<float>((sum[to] - sum[from]) / static_cast<double>(width));
  }
  return out;
}

}  // namespace

float SpeechDetector::Biquad::step(float x) {
  const float y = b0 * x + z1;
  z1 = b1 * x - a1 * y + z2;
  z2 = b2 * x - a2 * y;
  return y;
}

SpeechDetector::SpeechDetector() {
  const float ratio = std::pow(kHighestHz / kLowestHz, 1.0F / static_cast<float>(kSpeechBands));
  float low = kLowestHz;
  for (Biquad& f : bands_) {
    const float high = low * ratio;
    const float centre = std::sqrt(low * high);
    const float w = 2.0F * std::numbers::pi_v<float> * centre / static_cast<float>(kSpeechRate);
    const float alpha = std::sin(w) / (2.0F * centre / (high - low));
    const float a0 = 1.0F + alpha;
    f.b0 = alpha / a0;
    f.b1 = 0.0F;
    f.b2 = -alpha / a0;
    f.a1 = -2.0F * std::cos(w) / a0;
    f.a2 = (1.0F - alpha) / a0;
    low = high;
  }
}

void SpeechDetector::feed(std::span<const float> mono) {
  for (const float x : mono) {
    for (std::size_t b = 0; b < kSpeechBands; ++b) {
      const float y = bands_[b].step(x);
      sums_[b] += static_cast<double>(y) * y;
    }
    if (++filled_ < kSpeechFrame) continue;
    std::array<float, kSpeechBands>& frame = log_energy_.emplace_back();
    for (std::size_t b = 0; b < kSpeechBands; ++b) {
      frame[b] = static_cast<float>(std::log(sums_[b] / kSpeechFrame + kEnergyFloor));
      sums_[b] = 0.0;
    }
    filled_ = 0;
  }
}

std::vector<float> SpeechDetector::finish() const {
  const std::size_t n = log_energy_.size();
  if (n == 0) return {};
  // The syllabic modulation of each band, squared, averaged over the bands.
  std::vector<float> modulation(n, 0.0F);
  std::vector<float> band(n);
  for (std::size_t b = 0; b < kSpeechBands; ++b) {
    for (std::size_t i = 0; i < n; ++i) band[i] = log_energy_[i][b];
    const std::vector<float> fast = box(band, kSyllableFast);
    const std::vector<float> slow = box(band, kSyllableSlow);
    for (std::size_t i = 0; i < n; ++i) {
      const float m = fast[i] - slow[i];
      modulation[i] += m * m / static_cast<float>(kSpeechBands);
    }
  }
  const std::vector<float> passage = box(modulation, kSpeechWindow);
  // The rank of each frame in the file, brought back to [−0.5, 0.5]; equal frames (a digital silence) take
  // the same rank, that of the middle of their group, without a slope by position.
  std::vector<std::size_t> order(n);
  std::iota(order.begin(), order.end(), std::size_t{0});
  std::ranges::sort(order, [&](std::size_t a, std::size_t b) { return passage[a] < passage[b]; });
  std::vector<float> out(n);
  for (std::size_t r = 0; r < n;) {
    std::size_t end = r + 1;
    while (end < n && passage[order[end]] == passage[order[r]]) ++end;
    const double middle = (static_cast<double>(r + end - 1) / 2.0) / static_cast<double>(n) - 0.5;
    for (std::size_t k = r; k < end; ++k) out[order[k]] = static_cast<float>(middle);
    r = end;
  }
  return out;
}

std::vector<float> detect_speech(std::span<const float> mono) {
  SpeechDetector detector;
  detector.feed(mono);
  return detector.finish();
}

}  // namespace kirari::audio
