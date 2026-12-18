// The drift regulator, in simulation: a device that reads its queue at the requested ratio, a master clock
// that advances at 1 + offset, noisy readings every 1,024 frames at 48 kHz.
#include "audio/drift.h"

#include <cmath>
#include <cstdint>

#include <catch2/catch_test_macros.hpp>

#include "audio/pcm.h"

using kirari::audio::DriftRegulator;
using kirari::audio::limits::kMaxDriftCorrection;

namespace {

constexpr double kPeriodS = 1024.0 / 48'000.0;
constexpr std::int64_t kPeriodUs = 21'333;

// Reproducible pseudo-random noise, uniform in [-1, 1].
class Noise {
 public:
  double next() {
    state_ = state_ * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(state_ >> 11) / static_cast<double>(1ULL << 52) - 1.0;
  }

 private:
  std::uint64_t state_ = 42;
};

struct Run {
  double final_error_s = 0.0;
  double final_ratio = 1.0;
  double worst_correction = 0.0;
};

// offset: relative lead of the master clock (0.001 for 1.001); error_s: starting error.
Run simulate(DriftRegulator& regulator, double offset, double error_s, double seconds, double noise_s) {
  Noise noise;
  Run run;
  for (double t = 0.0; t < seconds; t += kPeriodS) {
    const double measured = error_s + noise_s * noise.next();
    const double ratio = regulator.update(std::llround(measured * 1e6), kPeriodUs);
    run.worst_correction = std::max(run.worst_correction, std::abs(ratio - 1.0));
    error_s += (ratio - (1.0 + offset)) * kPeriodS;  // audio advances at the ratio, the master at 1 + offset
  }
  run.final_error_s = error_s;
  run.final_ratio = regulator.ratio();
  return run;
}

constexpr double kBound = kMaxDriftCorrection + 1e-12;

}  // namespace

TEST_CASE("DriftRegulator: without gap or drift, no correction", "[audio][drift]") {
  DriftRegulator regulator;
  for (int i = 0; i < 100; ++i) CHECK(regulator.update(0, kPeriodUs) == 1.0);
}

TEST_CASE("DriftRegulator: the NTSC 1.001 drift is learned, the gap converges", "[audio][drift]") {
  DriftRegulator regulator;
  const Run run = simulate(regulator, 0.001, 0.030, 180.0, 0.002);
  CHECK(run.worst_correction <= kBound);
  CHECK(std::abs(run.final_error_s) < 0.001);
  CHECK(std::abs(run.final_ratio - 1.001) < 0.0001);
}

TEST_CASE("DriftRegulator: a slower master slows the audio down", "[audio][drift]") {
  DriftRegulator regulator;
  const Run run = simulate(regulator, -0.001, -0.030, 180.0, 0.002);
  CHECK(run.worst_correction <= kBound);
  CHECK(std::abs(run.final_error_s) < 0.001);
  CHECK(std::abs(run.final_ratio - 0.999) < 0.0001);
}

TEST_CASE("DriftRegulator: beyond 0.125%, the correction saturates without passing the bound",
          "[audio][drift]") {
  DriftRegulator regulator;
  const Run run = simulate(regulator, 0.003, 0.0, 60.0, 0.0);
  CHECK(run.worst_correction <= kBound);
  CHECK(std::abs(run.final_ratio - (1.0 + kMaxDriftCorrection)) < 1e-12);
  // The error grows: the player will realign abruptly beyond its threshold.
  CHECK(run.final_error_s < -0.05);
}

TEST_CASE("DriftRegulator: a huge gap stays bounded from the first measurement", "[audio][drift]") {
  DriftRegulator ahead;
  CHECK(std::abs(ahead.update(10'000'000, 0) - (1.0 - kMaxDriftCorrection)) < 1e-12);
  DriftRegulator behind;
  CHECK(std::abs(behind.update(-10'000'000, 0) - (1.0 + kMaxDriftCorrection)) < 1e-12);
}

TEST_CASE("DriftRegulator: restart keeps the learned drift, reset forgets it", "[audio][drift]") {
  DriftRegulator regulator;
  simulate(regulator, 0.001, 0.0, 180.0, 0.0);
  regulator.restart();
  CHECK(std::abs(regulator.update(0, kPeriodUs) - 1.001) < 0.0001);
  regulator.reset();
  CHECK(regulator.update(0, kPeriodUs) == 1.0);
}

TEST_CASE("DriftRegulator: maximal speed fit and a sound card 100 ppm slow, without a resync (A16-05)",
          "[audio][drift]") {
  // The master advances at the largest alignment (1.00125); the sound card, 100 ppm slower, asks for 1.00135.
  DriftRegulator regulator;
  const Run run =
      simulate(regulator, kirari::audio::limits::kMaxSpeedChangeCovered + 0.0001, 0.0, 1800.0, 0.002);
  CHECK(run.worst_correction <= kBound);
  CHECK(std::abs(run.final_error_s) < 0.005);  // far from the 50 ms abrupt realignment
}
