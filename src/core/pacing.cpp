// Réécrit d'après :
//   - the-database/mpv@5afefa76 player/video.c:706-716 (calc_best_speed) : la vitesse
//     ratio / rint(ratio) qui cale une image sur un nombre entier de vsyncs, bornée
//     par un écart maximal. Seul le multiple 1 est gardé : un motif 1-2 saccade.
// Comportement fixé par tests/unit/core/pacing_test.cpp.
#include "core/pacing.h"

#include <cmath>
#include <optional>

namespace kirari::core {
std::optional<double> vsync_lock(double refresh_hz, double output_fps) {
  if (!(refresh_hz > 0.0 && output_fps > 0.0)) return std::nullopt;
  const long long vsyncs = std::llround(refresh_hz / output_fps);
  if (vsyncs < 1 || vsyncs > pacing::kMaxVsyncsPerFrame) return std::nullopt;
  const double speed = refresh_hz / (static_cast<double>(vsyncs) * output_fps);
  if (std::abs(speed - 1.0) > pacing::kMaxSpeedChange) return std::nullopt;
  return speed;
}

}  // namespace kirari::core
