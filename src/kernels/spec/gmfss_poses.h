// Contract of "keep poses" (spec/poses.h) on GMFSS (spec/gmfss.h): each point of a and of b goes to its own
// instant, set by how far it moved in the previous pair. DRBA (routineLife1/DRBA, MIT license) does the same
// with GMFSS's splats, from the next image, which playback does not have.
//
// A splat takes one instant s for its whole side: the motion of each point is scaled instead, its metric
// included, before a splat at the side's instant (gmfss_side_time). Neither network nor splat changes, and
// the IFNet of the fusion keeps the instant of the pair.
//
// Tests: tests/unit/kernels/gmfss_poses_test.cpp.
#pragma once

#include "kernels/spec/fp_off_begin.h"  // IWYU pragma: keep

namespace kirari::kernels {

// The ratios of a pair, 2 planes at level 1, from motion1_1 of the previous pair (from a back to the image
// before it, on a's grid) and motion0_1, motion1_1 of this one:
//   plane 0, at each point x of a: r = pose_ratio(|motion1_1 before|, |motion0_1|)(x); a held previous pair
//   (equal images) counts for no displacement;
//   plane 1, at each point y of b: plane 0, before its rounding, read at y + motion1_1(y), clamped to the
//   plane, bilinear: the point of a that b's comes from.
inline constexpr int kGmfssRatioPlanes = 2;

// The scaled motion of side k at level l, for instant t in ]0, 1[: its three planes, the metric clamped to
// ±kGmfssMetricLimit first, times offset + gain × r, r the mean of the side's ratios over the square of
// 2^(l − 1) points that the point of the level covers. Its splat at gmfss_side_time(k, t) then puts each
// point at the instant pose_time(t, r) of its side. The splat clamps the metric again: scaled, it keeps its
// limit.
struct GmfssPoseScale {
  float offset = 0.0F;
  float gain = 0.0F;
};
constexpr GmfssPoseScale gmfss_pose_scale(int side, float t) {
  const float s = side == 0 ? t : 1.0F - t;
  // From a: pose_time / t; from b: (1 − pose_time) / (1 − t). The side nearest to the instant goes at twice
  // the ratio, whatever the instant.
  if ((side == 0) == (t < 0.5F)) return {.offset = 0.0F, .gain = 2.0F};
  return {.offset = 1.0F / s, .gain = -2.0F * (1.0F - s) / s};
}

}  // namespace kirari::kernels

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
