// Drift regulator: when the screen is master, audio follows it by reading its queue a little faster or slower
// (SDL_SetAudioStreamFrequencyRatio).
//
// Proportional-integral regulator on the filtered error. The integral term learns the constant drift (the
// sound card's clock against the host's); the correction stays bounded to limits::kMaxDriftCorrection, and
// the integral stops growing when it saturates.
#pragma once

#include <cstdint>

namespace kirari::audio {

struct DriftGains {
  double proportional = 0.1;  // per second of error: 10 ms of error give 0.1%
  double integral = 0.005;    // per second²: damping close to 0.7
  double smoothing_s = 1.0;   // time constant of the readings filter
};

class DriftRegulator {
 public:
  explicit DriftRegulator(DriftGains gains = {}) : gains_(gains) {}

  // error_us: audio time minus master time (> 0: audio is ahead). elapsed_us: since the previous reading.
  // Returns the rate ratio to apply, within 1 ± limits::kMaxDriftCorrection.
  double update(std::int64_t error_us, std::int64_t elapsed_us);
  double ratio() const { return ratio_; }
  // After a realignment: forgets the filter, keeps the learned drift.
  void restart() { primed_ = false; }
  // Master clock change: forgets everything.
  void reset();

 private:
  DriftGains gains_;
  double filtered_s_ = 0.0;
  double integral_ = 0.0;  // seconds × seconds
  double ratio_ = 1.0;
  bool primed_ = false;
};

}  // namespace kirari::audio
