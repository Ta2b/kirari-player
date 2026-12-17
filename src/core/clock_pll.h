// Second-order phase-locked loop for the audio clock. Pure.
//
// Each reading gives the raw offset between the audio clock and the reference; the loop filters it, follows a
// constant drift without error, resyncs at once beyond 20 ms, and proposes a speed correction bounded to
// ±0.05 %.
//
// The loop is tuned in time, not in readings: drift counts in µs per µs and the gains (Kp 0.1 and Ki 0.005
// for one reading every 20 ms) apply in proportion to the interval. A lost reading or a slower device
// (PipeWire quantum of 21 ms against 10 ms under WASAPI) changes neither the proposed speed nor the time
// constant.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace kirari::core {

class ClockPll {
 public:
  static constexpr double kKp = 0.1;
  static constexpr double kKi = 0.005;
  static constexpr double kStepUs = 20'000.0;
  static constexpr double kMaxSpeed = 0.0005;

  struct Out {
    double offset_us = 0.0;  // the filtered offset
    double speed = 1.0;      // proposed speed factor
  };

  // The reading interval for which kKp and kKi are given.
  static constexpr double kReferenceUs = 20'000.0;
  // Beyond it, the interval counts as this: a proportional gain above 1 would overshoot the measurement.
  static constexpr double kMaxIntervalUs = 5.0 * kReferenceUs;

  // measured_us: raw offset of this reading; interval_us: time since the previous one (<= 0: unknown, counted
  // as kReferenceUs).
  Out update(double measured_us, double interval_us) {
    if (!locked_ || std::abs(measured_us - phase_) > kStepUs) {
      phase_ = measured_us;
      rate_ = 0.0;
      locked_ = true;
    } else {
      const double dt = interval_us > 0.0 ? std::min(interval_us, kMaxIntervalUs) : kReferenceUs;
      const double share = dt / kReferenceUs;
      // The phase first advances by the drift followed during dt, then receives its share of the remaining
      // error.
      phase_ += rate_ * dt;
      const double error = measured_us - phase_;
      phase_ += std::min(kKp * share, 1.0) * error;
      rate_ += kKi * share * error / kReferenceUs;
    }
    return {.offset_us = phase_, .speed = 1.0 + std::clamp(rate_, -kMaxSpeed, kMaxSpeed)};
  }
  void reset() { locked_ = false; }

 private:
  double phase_ = 0.0;
  double rate_ = 0.0;  // followed drift, in µs per µs
  bool locked_ = false;
};

}  // namespace kirari::core
