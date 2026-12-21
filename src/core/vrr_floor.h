// The floor of a variable refresh rate (VRR) display: below its minimum frequency, the display repeats the
// frame by itself, at its own rhythm and not ours. Better to present the held frame again at equal intervals,
// all above the floor, than to let it last and then catch up (18.9 ms then 2 ms).
#pragma once

#include <algorithm>
#include <cstdint>

namespace kirari::core {

// The interval between two presentations of a frame held for hold_us, at most floor_us: hold /
// ceil(hold / floor), unless shortest_us bounds the number of presentations, which can leave it above. At or
// below the floor, or without a floor (floor_us ≤ 0), the frame is not presented again: hold_us is returned
// as is. shortest_us: the shortest interval the display holds (its maximum frequency; 0: unknown). Never more
// presentations than it holds: a tighter presentation appears at the next refresh and delays the next new
// frame by as much (measured with VRR at 165 Hz, 7 ms step: one frame in two presented again at 5.7 ms, the
// display held at 165 Hz, the next one shown at 12 ms instead of 7).
constexpr std::int64_t floor_step_us(std::int64_t hold_us, std::int64_t floor_us,
                                     std::int64_t shortest_us = 0) {
  if (hold_us <= 0 || floor_us <= 0 || hold_us <= floor_us) return hold_us;
  std::int64_t parts = (hold_us + floor_us - 1) / floor_us;
  if (shortest_us > 0) parts = std::min(parts, hold_us / shortest_us);
  return parts <= 1 ? hold_us : hold_us / parts;
}

// The floor in µs of a display whose minimum frequency is min_hz, with a 10 % margin; 0 if unknown.
constexpr std::int64_t vrr_floor_us(int min_hz) {
  if (min_hz <= 0) return 0;
  return static_cast<std::int64_t>(1'000'000.0 / (static_cast<double>(min_hz) * 1.1));
}

}  // namespace kirari::core
