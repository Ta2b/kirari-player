// Choosing the vsync on which to present a frame, with hysteresis.
//
// A frame aimed near the middle of two vsyncs goes sometimes on one, sometimes on the other depending on the
// jitter of the dates: at 24 fps on 60 Hz, the 3-2 pattern becomes 3-2-3-3-2. Near the middle, the rounding
// direction already taken is therefore kept; it only changes when the date leaves the band [0.5 − h; 0.5 + h]
// on the opposite side, without moving further than h away from it (a date near a vblank rounds by itself and
// says nothing about the direction to keep: its jitter does not flip it).
#pragma once

#include <cmath>
#include <cstdint>

namespace kirari::core {

inline constexpr double kVsyncHysteresis = 0.15;

class VsyncPicker {
 public:
  explicit VsyncPicker(double hysteresis = kVsyncHysteresis) : hysteresis_(hysteresis) {}

  // x: fractional number of the target vblank (VblankGrid::index_of). The number pick(x) would return,
  // without touching the hysteresis direction.
  std::int64_t peek(double x) const {
    const double floor_x = std::floor(x);
    const double fraction = x - floor_x;
    if (fraction < 0.5 - hysteresis_) return static_cast<std::int64_t>(floor_x);
    if (fraction > 0.5 + hysteresis_) return static_cast<std::int64_t>(floor_x) + 1;
    return static_cast<std::int64_t>(floor_x) + (up_ ? 1 : 0);
  }
  // Returns the chosen integer number, and remembers the rounding direction.
  std::int64_t pick(double x) {
    const double floor_x = std::floor(x);
    const double fraction = x - floor_x;
    if (fraction < 0.5 - hysteresis_) {
      if (fraction >= 0.5 - 2.0 * hysteresis_) up_ = false;
      return static_cast<std::int64_t>(floor_x);
    }
    if (fraction > 0.5 + hysteresis_) {
      if (fraction <= 0.5 + 2.0 * hysteresis_) up_ = true;
      return static_cast<std::int64_t>(floor_x) + 1;
    }
    return static_cast<std::int64_t>(floor_x) + (up_ ? 1 : 0);
  }

 private:
  double hysteresis_;
  bool up_ = false;
};

}  // namespace kirari::core
