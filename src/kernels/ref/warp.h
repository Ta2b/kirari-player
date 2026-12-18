// Reference of the backward warp by flow and of the blend of two images (spec/warp.h). Tests:
// tests/unit/kernels/warp_test.cpp.
#pragma once

#include <array>

#include "kernels/image.h"
#include "kernels/spec/poses.h"
#include "kernels/spec/warp.h"
#include "kernels/spec/warp_pan.h"

namespace kirari::kernels::ref {

// Motion estimated by RIFE in its padded tensors: 4 displacement planes (f0x, f0y, f1x, f1y) and a mask, all
// the same size, and the image's window in these planes.
struct Motion {
  std::array<PlaneF, 4> flow;
  PlaneF mask;
  Window area;
  RifeWarp warp = RifeWarp::Bilinear;  // the filter that reads a and b (the flow and the mask stay bilinear)
  // Overall motion (spec/warp_pan.h): estimated on a and b by the warp, outside keep poses.
  bool pan_lock = false;
  // Flow and mask estimated at the output's instant (DistilDRBA, direct RIFE): warp_blend_at reads them as
  // they are at any t, without going through the middle; t only serves the overall motion.
  bool at_instant = false;
};

// Global translation of b relative to a (spec/warp_pan.h), in image pixels; images of the same size, at least
// 16 × 16 (otherwise not reliable).
PanEstimate pan_estimate(const RgbImage& a, const RgbImage& b);

// Bilinear sample clamped to the plane (sample_plane), or to a window (sample_window). Refused: plane outside
// the contract, empty window or one that extends past the plane.
Result<float> sample(const PlaneF& p, float x, float y);
Result<float> sample(const PlaneF& p, const Window& area, float x, float y);

// A conforming motion: planes of the same size, non-empty window inside the planes.
Result<void> check_motion(const Motion& motion);

// Output = warped a × mask + warped b × (1 − mask), at the motion of the estimated instant.
Result<RgbImage> warp_blend(const RgbImage& a, const RgbImage& b, const Motion& motion);

// Instant t in ]0, 1[ from the motion estimated at the middle of the pair; t = 1/2 equals warp_blend. With
// at_instant, the motion is that of t, read as it is. Refused: t outside ]0, 1[.
Result<RgbImage> warp_blend_at(const RgbImage& a, const RgbImage& b, const Motion& motion, float t);

// Keep poses (spec/poses.h): warp_blend_at at each pixel's set instant, from the previous pair's motion; null
// previous: the previous pair was held (equal images). Refused: t outside ]0, 1[, motions outside the
// contract or of different sizes.
Result<RgbImage> warp_blend_poses(const RgbImage& a, const RgbImage& b, const Motion& motion,
                                  const Motion* previous, float t);

// The absolute displacement exceeded by 0.1 % of the window's pixels (99.9th percentile, not the maximum: an
// isolated pixel does not decide), in window pixels (k_flow_max).
Result<float> flow_max(const Motion& motion);

}  // namespace kirari::kernels::ref
