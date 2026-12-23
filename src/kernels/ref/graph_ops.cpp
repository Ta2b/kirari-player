#include "kernels/ref/graph_ops.h"

#include <algorithm>
#include <cmath>

namespace kirari::kernels::ref::graph {

double sample(const double* plane, int height, int width, double fy, double fx) {
  fy = std::clamp(fy, 0.0, static_cast<double>(height - 1));
  fx = std::clamp(fx, 0.0, static_cast<double>(width - 1));
  const int y0 = static_cast<int>(std::floor(fy));
  const int x0 = static_cast<int>(std::floor(fx));
  const int y1 = std::min(y0 + 1, height - 1);
  const int x1 = std::min(x0 + 1, width - 1);
  const double wy = fy - y0;
  const double wx = fx - x0;
  return (plane[at(y0, x0, width)] * (1.0 - wx) + plane[at(y0, x1, width)] * wx) * (1.0 - wy) +
         (plane[at(y1, x0, width)] * (1.0 - wx) + plane[at(y1, x1, width)] * wx) * wy;
}

Plane resize(const double* plane, int height, int width, int out_height, int out_width) {
  Plane out(static_cast<std::size_t>(out_height) * static_cast<std::size_t>(out_width));
  const double sy = static_cast<double>(height) / out_height;
  const double sx = static_cast<double>(width) / out_width;
  for (int y = 0; y < out_height; ++y) {
    for (int x = 0; x < out_width; ++x)
      out[at(y, x, out_width)] = sample(plane, height, width, (y + 0.5) * sy - 0.5, (x + 0.5) * sx - 0.5);
  }
  return out;
}

Plane depth_to_space(std::span<const double> y, int height, int width, int c) {
  Plane z(4 * static_cast<std::size_t>(height) * static_cast<std::size_t>(width));
  for (int row = 0; row < 2 * height; ++row) {
    for (int column = 0; column < 2 * width; ++column) {
      const int channel = 4 * c + 2 * (row % 2) + (column % 2);
      z[at(row, column, 2 * width)] = y[static_cast<std::size_t>(channel) * static_cast<std::size_t>(height) *
                                            static_cast<std::size_t>(width) +
                                        at(row / 2, column / 2, width)];
    }
  }
  return z;
}

Plane warp(const double* plane, int height, int width, const Plane& flow_x, const Plane& flow_y) {
  Plane out(static_cast<std::size_t>(height) * static_cast<std::size_t>(width));
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const std::size_t i = at(y, x, width);
      out[i] = sample(plane, height, width, y + flow_y[i], x + flow_x[i]);
    }
  }
  return out;
}

}  // namespace kirari::kernels::ref::graph
