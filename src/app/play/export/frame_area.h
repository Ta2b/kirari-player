// Where a frame goes in the exported picture. The file says a single pixel shape, the source's when it is
// opened; a broadcast that goes from 4:3 to 16:9 on the way only says so on its frames (PixelShape). Such a
// frame is shown whole, at the proportions it has on screen, between black bars. Pure.
#pragma once

#include <algorithm>
#include <cmath>

#include "app/play/export/export_job.h"
#include "app/play/session/pixel_shape.h"

namespace kirari::app::play {

struct FrameArea {
  int x0 = 0;
  int y0 = 0;
  int x1 = 0;
  int y1 = 0;
  friend bool operator==(const FrameArea&, const FrameArea&) = default;
};

// shown, file: the displayed width / height of the frame and of the whole picture, pixel shape included. The
// bars take an even number of pixels, those of the 4:2:0 chroma.
inline FrameArea frame_area(double shown, double file, ExportSize size) {
  FrameArea area{.x1 = size.width, .y1 = size.height};
  if (PixelShape::same(shown, file)) return area;
  const auto bar = [](int length, double kept) {
    const int even = 2 * static_cast<int>(std::lround(length * (1.0 - kept) / 4.0));
    return std::clamp(even, 0, std::max(0, (length - 2) / 4 * 2));
  };
  if (shown > file) {
    area.y0 = bar(size.height, file / shown);
    area.y1 = size.height - area.y0;
  } else {
    area.x0 = bar(size.width, shown / file);
    area.x1 = size.width - area.x0;
  }
  return area;
}

}  // namespace kirari::app::play
