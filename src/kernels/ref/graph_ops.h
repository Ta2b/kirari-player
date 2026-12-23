// The operators of the ONNX graphs that the CPU references of the fused networks share (rife_fused.cpp,
// drba_fused.cpp), on planes of doubles, without any rounding: each does what the ONNX one does, none of a
// kernel's shortcuts.
#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace kirari::kernels::ref::graph {

using Plane = std::vector<double>;

inline std::size_t at(int y, int x, int width) {
  return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
}

// Bilinear sample of an h × w plane at (fy, fx), coordinates brought into the plane (repeated edges).
double sample(const double* plane, int height, int width, double fy, double fx);

// Linear Resize, half-pixel coordinates, of an h × w plane into oh × ow (ONNX Resize, linear mode).
Plane resize(const double* plane, int height, int width, int out_height, int out_width);

// Channel c of the DepthToSpace of y (CRD, blocks of 2 × 2), whose planes are h × w: a plane of 2h × 2w.
Plane depth_to_space(std::span<const double> y, int height, int width, int c);

// GridSample (aligned corners, repeated edges) of an h × w plane by the flow (pixels). The graph's normalized
// grid, base + flow × step brought back by (g + 1) / 2 × (n - 1), is exactly x + flow: it is computed this
// way.
Plane warp(const double* plane, int height, int width, const Plane& flow_x, const Plane& flow_y);

}  // namespace kirari::kernels::ref::graph
