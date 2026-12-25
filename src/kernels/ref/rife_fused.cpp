#include "kernels/ref/rife_fused.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

#include "kernels/ref/graph_ops.h"

namespace kirari::kernels::ref {
namespace {

using graph::at;
using graph::Plane;
using graph::resize;

// Catmull-Rom sample (spec/rife_fused.h: RifeWarp): position brought into the plane, points repeated at the
// edge, output clamped to the minimum and maximum of the four central points (local anti-ringing).
double sample_cubic(const double* plane, int height, int width, double fy, double fx) {
  fy = std::clamp(fy, 0.0, static_cast<double>(height - 1));
  fx = std::clamp(fx, 0.0, static_cast<double>(width - 1));
  const int y0 = static_cast<int>(std::floor(fy));
  const int x0 = static_cast<int>(std::floor(fx));
  const std::array<double, 4> wy = catmull_rom_weights(fy - y0);
  const std::array<double, 4> wx = catmull_rom_weights(fx - x0);
  double sum = 0.0;
  double lo = std::numeric_limits<double>::infinity();
  double hi = -std::numeric_limits<double>::infinity();
  for (int j = 0; j < 4; ++j) {
    const int yy = std::clamp(y0 - 1 + j, 0, height - 1);
    double row = 0.0;
    for (int i = 0; i < 4; ++i) {
      const double v = plane[at(yy, std::clamp(x0 - 1 + i, 0, width - 1), width)];
      row += v * wx[static_cast<std::size_t>(i)];
      if ((i == 1 || i == 2) && (j == 1 || j == 2)) {
        lo = std::min(lo, v);
        hi = std::max(hi, v);
      }
    }
    sum += row * wy[static_cast<std::size_t>(j)];
  }
  return std::clamp(sum, lo, hi);
}

// Channels first .. first + count - 1 of Z_k = DepthToSpace(Y_k) (CRD, block 2), brought to full resolution
// by the block's output Resize (factor d_k; none for d_k = 1).
std::vector<Plane> upscaled_z(const RifeFusedState& s, int k, int first, int count) {
  const int d = s.plan.reduce[static_cast<std::size_t>(k)];
  const int yh = s.height / (2 * d);
  const int yw = s.width / (2 * d);
  std::vector<Plane> planes;
  for (int c = first; c < first + count; ++c) {
    Plane z = graph::depth_to_space(s.y[static_cast<std::size_t>(k)], yh, yw, c);
    planes.push_back(d == 1 ? std::move(z) : resize(z.data(), 2 * yh, 2 * yw, s.height, s.width));
  }
  return planes;
}

// The accumulated flow of blocks 0 .. blocks-1: Σ d_i × flow of Z_i, at full resolution (4 planes).
std::vector<Plane> accumulated_flow(const RifeFusedState& s, int blocks) {
  const std::size_t area = static_cast<std::size_t>(s.height) * static_cast<std::size_t>(s.width);
  std::vector<Plane> flow(static_cast<std::size_t>(kFusedFlowChannels), Plane(area, 0.0));
  for (int i = 0; i < blocks; ++i) {
    const double scale = s.plan.reduce[static_cast<std::size_t>(i)];
    const std::vector<Plane> z = upscaled_z(s, i, 0, kFusedFlowChannels);
    for (std::size_t c = 0; c < flow.size(); ++c) {
      for (std::size_t p = 0; p < area; ++p) flow[c][p] += z[c][p] * scale;
    }
  }
  return flow;
}

// The warp of the end of the network, by one or the other sample (RifeWarp). It does not read planes 7 to 10
// of the input, the graph's grid, which the FP16 of the v1 input rounds.
Plane warp(const RifeFusedState& s, const double* plane, const Plane& flow_x, const Plane& flow_y,
           RifeWarp kind = RifeWarp::Bilinear) {
  if (kind == RifeWarp::Bilinear) return graph::warp(plane, s.height, s.width, flow_x, flow_y);
  Plane out(static_cast<std::size_t>(s.height) * static_cast<std::size_t>(s.width));
  for (int y = 0; y < s.height; ++y) {
    for (int x = 0; x < s.width; ++x) {
      const std::size_t i = at(y, x, s.width);
      out[i] = sample_cubic(plane, s.height, s.width, y + flow_y[i], x + flow_x[i]);
    }
  }
  return out;
}

}  // namespace

std::vector<double> rife_fused_block_input(const RifeFusedState& s, int k) {
  const std::size_t area = static_cast<std::size_t>(s.height) * static_cast<std::size_t>(s.width);
  const int d = s.plan.reduce[static_cast<std::size_t>(k)];
  std::vector<Plane> planes;  // the full-resolution Concat, one plane per channel
  const auto plane_of = [](const std::vector<double>& v, std::size_t index, std::size_t size) {
    return Plane(v.begin() + static_cast<std::ptrdiff_t>(index * size),
                 v.begin() + static_cast<std::ptrdiff_t>((index + 1) * size));
  };
  if (k == 0) {
    for (std::size_t c = 0; c < 6; ++c) planes.push_back(plane_of(s.input, c, area));
    for (int c = 0; c < kFusedImages * kFusedEncodePlanes; ++c)
      planes.push_back(plane_of(s.encode, static_cast<std::size_t>(c), area));
    planes.push_back(plane_of(s.input, 6, area));
  } else {
    const std::vector<Plane> flow = accumulated_flow(s, k);
    for (std::size_t n = 0; n < 2; ++n) {  // image n then, further on, its encoding
      const Plane& fx = flow[2 * n];
      const Plane& fy = flow[2 * n + 1];
      for (std::size_t c = 0; c < 3; ++c)
        planes.push_back(warp(s, s.input.data() + (3 * n + c) * area, fx, fy));
    }
    for (std::size_t n = 0; n < 2; ++n) {
      for (std::size_t c = 0; c < 4; ++c)
        planes.push_back(warp(s, s.encode.data() + (4 * n + c) * area, flow[2 * n], flow[2 * n + 1]));
    }
    planes.push_back(plane_of(s.input, 6, area));
    for (Plane& p : upscaled_z(s, k - 1, kFusedFlowChannels, kFusedAttributeChannels))
      planes.push_back(std::move(p));
    for (const Plane& p : flow) {
      Plane scaled(area);
      for (std::size_t i = 0; i < area; ++i) scaled[i] = p[i] / d;
      planes.push_back(std::move(scaled));
    }
  }
  const int oh = s.height / d;
  const int ow = s.width / d;
  std::vector<double> out;
  out.reserve(planes.size() * static_cast<std::size_t>(oh) * static_cast<std::size_t>(ow));
  for (const Plane& p : planes) {
    const Plane small = d == 1 ? p : resize(p.data(), s.height, s.width, oh, ow);
    out.insert(out.end(), small.begin(), small.end());
  }
  return out;
}

RifeFusedResult rife_fused_finish(const RifeFusedState& s, RifeWarp kind) {
  const std::size_t area = static_cast<std::size_t>(s.height) * static_cast<std::size_t>(s.width);
  const int last = s.plan.blocks - 1;
  std::vector<Plane> flow = accumulated_flow(s, last);
  const std::vector<Plane> z = upscaled_z(s, last, 0, 5);  // flow (4) and mask (1) of the last block
  for (std::size_t c = 0; c < flow.size(); ++c) {
    for (std::size_t p = 0; p < area; ++p) flow[c][p] += z[c][p];
  }
  RifeFusedResult result;
  result.mask.resize(area);
  for (std::size_t p = 0; p < area; ++p) result.mask[p] = 1.0 / (1.0 + std::exp(-z[4][p]));
  result.image.resize(3 * area);
  for (std::size_t c = 0; c < 3; ++c) {
    const Plane a = warp(s, s.input.data() + c * area, flow[0], flow[1], kind);
    const Plane b = warp(s, s.input.data() + (3 + c) * area, flow[2], flow[3], kind);
    for (std::size_t p = 0; p < area; ++p)
      result.image[c * area + p] = a[p] * result.mask[p] + b[p] * (1.0 - result.mask[p]);
  }
  for (const Plane& p : flow) result.flow.insert(result.flow.end(), p.begin(), p.end());
  return result;
}

}  // namespace kirari::kernels::ref
