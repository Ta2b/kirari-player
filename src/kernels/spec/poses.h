// Contract of "keep poses": DRBA (Distance Ratio Based Adjuster, routineLife1/DRBA, MIT license,
// models/drm.py: calc_drm_rife in linear mode) adapted to the warp of spec/warp.h and to real-time playback.
//
// DRBA sets each pixel's instant by the ratio of the distances it travels before and after the central image:
// a character animated on twos over a pan on ones keeps its rhythm (it holds its pose then changes at once)
// while the background slides. The original DRBA reads the pair's next image; playback does not have it yet.
// Here, the distance after is taken equal to the one before, the animation's cadence (on ones, on twos)
// repeating from one pair to the next: this is exactly DRBA for regular motion and for animation on twos, its
// two textbook cases.
//
// Written for this repository. Tests: tests/unit/kernels/warp_test.cpp.
#pragma once

#include "kernels/spec/fp_off_begin.h"  // IWYU pragma: keep

namespace kirari::kernels {

// For output pixel (u, v) of the motion grid (spec/warp.h), at instant t of pair (a, b), with the motion at
// the middle of the pair and that of the previous pair (same grid):
//
// 1. tp = t, then kPoseIterations times: the point seen at (u, v) at instant tp: (u2, v2) = (u, v) − ((1 −
//    tp) f0 + tp f1)(u, v), its displacement D = f1(u2, v2) − f0(u2, v2), its position in a: pa = (u, v) − tp
//    D; its displacement in the previous pair: q = pa − f1'(pa), then q = pa − f1'(q), D' = f1'(q) − f0'(q)
//    (f0', f1': motion of the previous pair); a held previous pair (equal images) gives D' = 0; ratio r =
//    (|D'| + ε) / (|D'| + |D| + 2ε), ε = kPoseEpsilon; tp = pose_time(t, r), clamped to [kPoseTimeLimit, 1 −
//    kPoseTimeLimit].
// 2. The output is warp_blend_at at time tp for this pixel (spec/warp.h: motion from the middle, blend law
//    included).
//
// r = 1/2 (regular motion) leaves tp = t. r = 0 (the previous pair did not move, this pixel is animated on
// twos) holds a until the middle of the pair, then switches to b.
inline constexpr int kPoseIterations = 2;
inline constexpr float kPoseEpsilon = 0.01F;  // grid pixels
inline constexpr float kPoseTimeLimit = 1e-3F;

// Set instant: 2 t r before the middle of the pair (DRBA seen from a), 1 − 2 (1 − t) r from the middle on
// (seen from b, the distance after taken equal to the one before).
constexpr float pose_time(float t, float r) {
  return t < 0.5F ? 2.0F * t * r : 1.0F - 2.0F * (1.0F - t) * r;
}

// The ratio of a point that moved by before in the previous pair and moves by now in this one, in grid
// pixels.
constexpr float pose_ratio(float before, float now) {
  return (before + kPoseEpsilon) / (before + now + 2.0F * kPoseEpsilon);
}

}  // namespace kirari::kernels

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
