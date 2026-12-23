// The enlargement, by the display, of a frame graded before the warp. libplacebo enlarges an SDR source in
// linear light under a sigmoid, which keeps the filter from overshooting at the edges; an HDR image is
// enlarged in its PQ codes, without it (libplacebo v7.387, renderer.c, pass_scale_main). Graded first, an
// edge thus glowed at 570 nits beside a flat area of 360, against 388 when the grade comes after the
// enlargement.
//
// This hook, before and after the filter, makes it work where it would have on the source: the grade's curve
// (grade_curve.h) read back to the source's light, then libplacebo's sigmoid. Above the source's white
// (emitters), in proportion to the graded light, which the curve of grays no longer describes.
#pragma once

#include <array>

#include <libplacebo/shaders/custom.h>

#include "render/grade_curve.h"

namespace kirari::render {

// The display enlarges `image` to fill `target`: by libplacebo's rule, neither side reduced.
bool enlarged(const pl_rect2df& image, const pl_rect2df& target);

class GradedScaleHook {
 public:
  GradedScaleHook() = default;
  GradedScaleHook(const GradedScaleHook&) = delete;
  GradedScaleHook& operator=(const GradedScaleHook&) = delete;
  GradedScaleHook(GradedScaleHook&&) = delete;
  GradedScaleHook& operator=(GradedScaleHook&&) = delete;
  ~GradedScaleHook() = default;

  // The hook of the coming render, for the curve of the grade its image carries. To set only on an image the
  // display enlarges: at its size, it would cost a pass for nothing.
  const pl_hook* hook_for(const GradeCurve& curve);

 private:
  static pl_hook_res run(void* priv, const pl_hook_params* params);
  pl_hook_res apply(const pl_hook_params& params) const;

  pl_hook hook_{};
  GradeCurve curve_;
  float white_nits_ = 0.0F;
};

}  // namespace kirari::render
