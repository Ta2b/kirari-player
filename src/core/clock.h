// Playback master clock. Usually audio publishes it, on any display; when locked to the display (or without
// sound), present publishes it and audio follows by resampling. present and gpu read it without waiting. Part
// of core_types: no dependency outside the standard library.
#pragma once

#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>

namespace kirari {

// Host instant in microseconds, on the monotonic clock shared by all threads.
inline std::int64_t host_now_us() {
  const auto now = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration_cast<std::chrono::microseconds>(now).count();
}

// Reference point of a clock: media time equals media_us at host instant host_us, then advances by rate media
// microseconds per host microsecond.
struct ClockSnapshot {
  std::int64_t media_us = 0;
  std::int64_t host_us = 0;
  double rate = 0.0;        // 0 when paused, 1 at nominal speed
  std::uint32_t epoch = 0;  // epoch of the Flush the position comes from
  bool valid = false;       // false: position unknown since the last Flush

  // Media time extrapolated to host instant host.
  std::int64_t media_at(std::int64_t host) const {
    const auto here = static_cast<std::uint64_t>(host), origin = static_cast<std::uint64_t>(host_us);
    const double delta =
        host >= host_us ? static_cast<double>(here - origin) : -static_cast<double>(origin - here);
    const double offset = std::round(delta * rate);
    constexpr double limit = 0x1p63;
    constexpr auto minimum = std::numeric_limits<std::int64_t>::min();
    constexpr auto maximum = std::numeric_limits<std::int64_t>::max();
    if (std::isnan(offset)) return media_us;
    if (offset >= limit || offset < -limit) {
      const double sum = static_cast<double>(media_us) + offset;
      if (sum >= limit) return maximum;
      if (sum <= -limit) return minimum;
      return static_cast<std::int64_t>(sum);
    }
    const auto step = static_cast<std::int64_t>(offset);
    if (step > 0 && media_us > maximum - step) return maximum;
    if (step < 0 && media_us < minimum - step) return minimum;
    return media_us + step;
  }
};

// What present and gpu read, whoever the master is. A single thread writes.
class MasterClock {
 public:
  virtual ~MasterClock() = default;
  virtual ClockSnapshot snapshot() const = 0;
};

}  // namespace kirari
