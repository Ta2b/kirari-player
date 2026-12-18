// Test scene of the overall motion (kernels/spec/warp_pan.h), shared by the reference and the backends: a
// smooth texture, b the same shifted by (kPanDx, kPanDy) px, and a uniform RIFE flow equal to the overall
// motion at the middle (the replacement grazes no threshold there).
#pragma once

#include <cmath>

#include "kernels/image.h"
#include "kernels/ref/warp.h"

namespace kirari::test {

inline constexpr float kPanDx = 0.6F;
inline constexpr float kPanDy = 0.2F;

inline float pan_texture(float x, float y, int c) {
  const float fc = static_cast<float>(c);
  return 0.5F + 0.3F * std::sin(0.31F * x + 0.17F * y + fc) +
         0.15F * std::cos(0.13F * x - 0.29F * y + 2.0F * fc);
}

// w × h image of the content shifted by (dx, dy): each point reads the texture at (x − dx, y − dy).
inline kernels::RgbImage pan_image(int w, int h, float dx, float dy) {
  kernels::RgbImage image(w, h);
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        image.planes[static_cast<std::size_t>(c)].at(x, y) =
            pan_texture(static_cast<float>(x) - dx, static_cast<float>(y) - dy, c);
      }
    }
  }
  return image;
}

// Uniform flow (f0x, f0y, f1x, f1y) and mask 1/2 on w × h planes, whole window.
inline kernels::ref::Motion pan_motion(int w, int h, float f0x, float f0y, float f1x, float f1y) {
  kernels::ref::Motion m{.flow = {kernels::PlaneF(w, h, f0x), kernels::PlaneF(w, h, f0y),
                                  kernels::PlaneF(w, h, f1x), kernels::PlaneF(w, h, f1y)},
                         .mask = kernels::PlaneF(w, h, 0.5F),
                         .area = {0, 0, w, h}};
  return m;
}

}  // namespace kirari::test
