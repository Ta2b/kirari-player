// The window's size at creation. SDL counts it in points under macOS and Wayland (pixel density does the
// rest), in screen pixels under Windows and X11: there, 1280 × 720 would become a small window on a screen at
// 150 % or 200 %, whose interface, scaled by the desktop, would overflow.
#pragma once

#include <algorithm>
#include <cmath>

namespace kirari::app::play {

struct WindowSize {
  int width = 0;
  int height = 0;
  bool operator==(const WindowSize&) const = default;
};

// The desktop scale of the default window: the interface's when it is larger. Outside Windows and macOS the
// interface enlarges itself on a large screen left at 100 % (ui_scale.h), or as chosen in the settings; in a
// window that stayed at 1280 × 720 pixels, the home screen no longer fitted.
constexpr float default_window_scale(float desktop, float interface_scale) {
  return std::max(desktop, interface_scale);
}

// width × height points for a window whose desktop scale, relative to SDL's coordinates, is content_scale
// (SDL_GetWindowDisplayScale / SDL_GetWindowPixelDensity): multiplied when it exceeds 1, then brought back if
// needed to 9/10 of the screen's usable area (usable_width × usable_height, 0: unknown), proportions kept.
// Without a scale, unchanged.
inline WindowSize window_size_for(int width, int height, float content_scale, int usable_width,
                                  int usable_height) {
  if (!(content_scale > 1.01F)) return {.width = width, .height = height};
  double w = static_cast<double>(width) * content_scale;
  double h = static_cast<double>(height) * content_scale;
  if (usable_width > 0 && usable_height > 0) {
    const double fit = std::min({1.0, usable_width * 0.9 / w, usable_height * 0.9 / h});
    w *= fit;
    h *= fit;
  }
  return {.width = std::max(width, static_cast<int>(std::lround(w))),
          .height = std::max(height, static_cast<int>(std::lround(h)))};
}

}  // namespace kirari::app::play
