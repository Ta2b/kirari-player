// Fitting the frame rate to a fixed-rate display: the output must hold a whole number k of vsyncs per frame,
// otherwise the 1-2 pattern (x4 at 144 Hz) judders. This file gives the playback speed that catches up the
// difference.
#pragma once

#include <cstdint>
#include <optional>

#include "core/profile.h"
#include "core/types.h"

namespace kirari::core {

namespace pacing {
// Audio follows the speed by resampling, bounded to 0.125 %.
inline constexpr double kMaxSpeedChange = 0.00125;
inline constexpr int kMaxVsyncsPerFrame = 16;
}  // namespace pacing

// The playback speed that makes each frame at output_fps hold a whole number of vsyncs of a fixed-rate
// display at refresh_hz, within kMaxSpeedChange; nothing if no fit is possible (output faster than the
// display, ratio too far from an integer, unknown value). Nothing is not "fitted at speed 1".
std::optional<double> vsync_lock(double refresh_hz, double output_fps);

}  // namespace kirari::core
