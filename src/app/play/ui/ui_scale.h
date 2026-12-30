// The interface size: the desktop scale, or the one chosen in General > Application. GNOME leaves a 24-inch
// 2560×1440 screen at 100% where Windows offers 125%: the menu would look tiny and jagged there. Outside
// Windows and macOS, whose scale is the one the system recommends, automatic mode therefore enlarges a large
// screen left at 100%.
#pragma once

#include <algorithm>

#include "core/profile.h"

namespace kirari::app::play {

// The chosen size, in percent; 0: automatic.
inline constexpr core::Range<int> kUiScalePercent{100, 200};

// Whether the scale depends on the screen height: automatic mode, on a desktop that neither recommends a
// scale nor enlarges anything.
constexpr bool scale_reads_height(int percent, float system, bool trust_system) {
  return percent <= 0 && !trust_system && !(system > 1.0F);
}

// The automatic scale, from the desktop's and the screen height in pixels. trust_system: the system picks a
// recommended scale itself (Windows, macOS), kept as is.
constexpr float auto_ui_scale(float system, int display_height, bool trust_system) {
  if (!(system > 0.0F)) system = 1.0F;
  if (!scale_reads_height(0, system, trust_system)) return system;
  if (display_height >= 2160) return 1.5F;
  if (display_height >= 1440) return 1.25F;
  return system;
}

// The interface scale: percent (kUiScalePercent) if the user chose one, automatic otherwise.
constexpr float ui_scale(int percent, float system, int display_height, bool trust_system) {
  if (percent > 0)
    return static_cast<float>(std::clamp(percent, kUiScalePercent.lo, kUiScalePercent.hi)) / 100.0F;
  return auto_ui_scale(system, display_height, trust_system);
}

// The least a window holds, in points: under it, the settings and the playback bar no longer have the place
// of their texts.
inline constexpr float kLeastPointsWide = 640.0F;
inline constexpr float kLeastPointsHigh = 360.0F;

// The scale in a window of width × height pixels: it gives way in a window too small for it, down to 100 %,
// by steps: each size is a new set of glyphs, and a window being resized would make one per pixel.
constexpr float scale_in_window(float scale, int width, int height) {
  if (width <= 0 || height <= 0) return scale;
  const float fits =
      std::min(static_cast<float>(width) / kLeastPointsWide, static_cast<float>(height) / kLeastPointsHigh);
  constexpr float kSteps = 20.0F;
  const float stepped = static_cast<float>(static_cast<int>(fits * kSteps + 0.01F)) / kSteps;
  return std::min(scale, std::max(stepped, 1.0F));
}

}  // namespace kirari::app::play
