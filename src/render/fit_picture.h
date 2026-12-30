// The place of a picture on the output: whole, centered, at its proportions.
#pragma once

#include <cmath>

#include <libplacebo/common.h>

namespace kirari::render {

// `image`: the part of the frame shown, in whole pixels; shape: its pixels' width / height. A picture that
// takes its own size on the output is put on whole points: libplacebo carries the fraction of a point left by
// the centering over to `image`, does not scale, and its later stages then refuse the hooks that return a
// picture starting at 0, the grade among them.
inline pl_rect2df fit_picture(const pl_rect2df& image, pl_rect2df output, float shape) {
  pl_rect2df_aspect_set(&output, pl_rect2df_aspect(&image) * shape, 0.0F);
  const float x = std::round(output.x0);
  const float y = std::round(output.y0);
  const float width = image.x1 - image.x0;
  const float height = image.y1 - image.y0;
  if (std::round(output.x1) - x == width && std::round(output.y1) - y == height)
    return {x, y, x + width, y + height};
  return output;
}

}  // namespace kirari::render
