// Vsync phase of a fixed-rate display, followed over instants when a vsync was seen (µs, host clock). Pure.
// An instant is only a measurement if the display imposed it: the return of an acquire that waited for an
// image to be released (full FIFO queue). The time when a presentation is submitted or returned by the driver
// is not one: it follows the time chosen by the loop, itself drawn from this phase, and the phase would feed
// on itself without ever seeing the display.
//
// The position of each instant modulo the period is a point on a circle; their exponential average (a vector)
// gives the phase, and its length says whether they agree. The phase is only known (known) after kMinNotes
// instants that agree: arbitrary instants, spread over the period, never make it known. It follows the drift
// of the display and of the clock without accumulating error.
#pragma once

#include <cstdint>

namespace kirari::core {

class VsyncPhase {
 public:
  static constexpr double kSmoothing = 0.08;
  // Enough instants for the average to have almost all its weight (1 − 0.92²⁴ = 0.86): over 2,000 draws of
  // ten minutes, random instants never pass the agreement threshold (4 times in 2,000 with 8 instants). The
  // price: the phase of a 60 Hz display is known after 0.4 s of seen vsyncs.
  static constexpr int kMinNotes = 24;
  // Length of the mean vector above which the instants agree: 0.8 is a standard deviation of about a tenth of
  // a period; random instants give 0.2 to 0.4.
  static constexpr double kAgreement = 0.8;
  // Without an instant seen for this long (no acquire waited, GPU barely keeping up), the phase ages with the
  // gap between the announced and the real period (8 µs per vsync for 165 Hz announced at 164.78 real: 1.3 ms
  // per second); beyond it, it is held as unknown and instants no longer align on it.
  static constexpr std::int64_t kStaleUs = 500'000;

  // The period changed (another display, another mode): the phase starts over.
  void set_period(std::int64_t period_us);
  std::int64_t period_us() const { return period_us_; }
  // A vsync seen at host_us.
  void note(std::int64_t host_us);
  bool known() const;
  // Known, and an instant seen less than kStaleUs before host_us.
  bool fresh(std::int64_t host_us) const { return known() && host_us - last_note_us_ <= kStaleUs; }
  // The vsync (host instant) closest to host_us; host_us if the phase is unknown.
  std::int64_t nearest(std::int64_t host_us) const;  // not "near": a windows.h macro

 private:
  double phase_us() const;  // modulo period_us_, in [0, period)
  std::int64_t period_us_ = 0;
  double cos_ = 0.0;  // exponential average of the point on the circle
  double sin_ = 0.0;
  double weight_ = 0.0;  // weight received by the average: corrects its start from zero
  int notes_ = 0;
  std::int64_t last_note_us_ = 0;
};

}  // namespace kirari::core
