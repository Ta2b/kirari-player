// Phase locking of the speed on a fixed-rate display. Pure.
//
// core/pacing.h fits the frequency: the speed that makes each frame hold a whole number of vsyncs. But the
// display frequency is only known to a few thousandths of a hertz (0.002 Hz at 144 Hz: 14 parts per million).
// Without catching up the remainder, the frame deadline slowly slides over the vblank grid, and a frame is
// doubled or skipped each time it crosses the middle between two vblanks (one every eight minutes at 144 Hz).
//
// This loop brings the frame deadline back onto the vblank: each new frame gives its position on the measured
// grid, as a fraction of a period (0: right on a vblank; ±0.5: midway between two), and the speed receives a
// correction proportional to this smoothed position, bounded to kMaxTrim. It only changes in steps of kStep
// and at most once per kMinGapUs: audio, which follows the speed by resampling, does not receive an order per
// frame.
//
// A frame late on its vblank (positive position) asks to go faster: positive correction. Steady state: for a
// frequency error e, the position settles at e / kGain (14 parts per million: 0.07 period), far from the
// middle; time constant of one period / kGain (35 s at 144 Hz).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace kirari::core {

class PhaseTrim {
 public:
  static constexpr double kGain = 200e-6;     // correction per period of offset
  static constexpr double kMaxTrim = 100e-6;  // ±0.01 %: under the bound of the sync (pacing.h)
  static constexpr double kStep = 2e-6;       // step of the published correction
  static constexpr double kSmoothing = 0.05;  // smoothing of the position, per frame
  static constexpr std::int64_t kMinGapUs = 1'000'000;
  static constexpr int kMinSamples = 24;  // positions seen before the first correction

  // The position of a new frame on the vblank grid: its fractional index (VblankGrid::index_of of the instant
  // where its pts falls on the clock). Returns true when the published correction changes.
  bool note(double vblank_index, std::int64_t now_us) {
    const double position = vblank_index - std::round(vblank_index);  // [−0,5 ; 0,5]
    if (samples_ == 0) {
      position_ = position;
    } else {
      // The shortest distance: a position going from +0.49 to −0.49 only moved by 0.02.
      double delta = position - position_;
      delta -= std::round(delta);
      position_ += kSmoothing * delta;
      position_ -= std::round(position_);
    }
    samples_ = std::min(samples_ + 1, kMinSamples);
    if (samples_ < kMinSamples || now_us - changed_us_ < kMinGapUs) return false;
    const double wanted = std::clamp(kGain * position_, -kMaxTrim, kMaxTrim);
    const double stepped = std::round(wanted / kStep) * kStep;
    if (stepped == trim_) return false;
    trim_ = stepped;
    changed_us_ = now_us;
    return true;
  }

  // The speed correction to add to the fit's (0: none).
  double trim() const { return trim_; }
  // The smoothed position, as a fraction of a period.
  double position() const { return position_; }
  // Another display, another frame rate, seek, fit turned off: everything starts over.
  void reset() { *this = PhaseTrim{}; }

 private:
  double position_ = 0.0;
  double trim_ = 0.0;
  int samples_ = 0;
  std::int64_t changed_us_ = -kMinGapUs;
};

}  // namespace kirari::core
