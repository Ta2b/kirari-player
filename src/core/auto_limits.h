// Auto mode limits (interpolation in Instant mode, core/free_rate.h): the highest multiplier the display
// shows for a source frame rate, and the refresh rate the chosen cap leaves. Pure.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace kirari::core {

// ×10, the limit of the grid and of the stages (kMaxInstantsPerPair): enough to follow a 240 Hz display all
// the way (×10.01 for 23.976 fps at a fixed refresh rate).
inline constexpr int kAutoMaxStep = 10;

// The largest integer multiplier whose rate stays under the display refresh rate for a `source_fps` source; 1
// if the display or the frame rate is unknown. A 1 % margin (24.0 fps ×6 on a display announced at 143.99 Hz,
// which the playback speed catches up).
inline int auto_ceiling(double display_hz, double source_fps) {
  // Outside [5, 240] fps: a wrong frame rate (VFR, time base). NaN fails comparisons like 0.
  if (!(display_hz > 0.0) || !(source_fps >= 5.0) || source_fps > 240.0) return 1;
  const double limit = display_hz * 1.01;
  int best = 1;
  for (int step = 2; step <= kAutoMaxStep; ++step) {
    if (source_fps * step <= limit) best = step;
  }
  return best;
}

// The refresh rate the Auto cap takes for the display: the lower of the chosen cap (cap > 0, in fps) and the
// display; unknown display (<= 0): unchanged.
inline double auto_limit_hz(double display_hz, int cap) {
  if (display_hz <= 0.0 || cap <= 0) return display_hz;
  return std::min(display_hz, static_cast<double>(cap));
}

// The rate that Steady pacing really gives for a cap `cap` (fps): a whole number of refreshes per frame, with
// the same rounding as FreeGrid::pair_step (1/32 of a period of tolerance). At 165 Hz, a cap from 100 to 146
// fps gives 82.5 fps, and 160 gives 165: the menu says so. Unknown cap or display (<= 0): cap as is.
inline double steady_cap_fps(double display_hz, int cap) {
  if (!(display_hz > 0.0) || cap <= 0) return cap;
  const auto vsync = static_cast<std::int64_t>(std::llround(1e6 / display_hz));
  const auto gap = static_cast<std::int64_t>(std::llround(1e6 / cap));
  const std::int64_t periods = std::max<std::int64_t>((gap - vsync / 32 + vsync - 1) / vsync, 1);
  return display_hz / static_cast<double>(periods);
}

}  // namespace kirari::core
