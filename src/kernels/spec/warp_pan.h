// Contract of the "overall motion" of RIFE's warp (pan_lock setting, [interpolation] of play.toml): a global
// translation of the pair, finely estimated on the images, replaces RIFE's flow where it is small and close
// to it; under half a pixel of displacement, the blend slides toward a linear cross-fade.
//
// Why (docs/interpolation.md, "Overall motion"): on a slow pan, RIFE sees the sub-pixel poorly (0.2 px for 1
// real px, nothing at 0.3 px) and its flow varies from one cel to the next: the lines wobble, and the blend
// law sticks the instants to the nearest source (judder). A translation measured to a hundredth of a pixel
// gives everything that slides together the same displacement.
//
// Estimation (pan_estimate in ref, pan_global.comp, pan_global in CUDA (warp.cu)), once per warp call, on the
// luma (kPanLumaR, kPanLumaG, kPanLumaB) of images a and b at the warp's size (w × h):
//   mx = max(4, w / 12), my = max(4, h / 12); kPanGrid × kPanGrid integer points
//   px = mx + (i · (w − 2 mx)) / kPanGrid, py = my + (j · (h − 2 my)) / kPanGrid (integer divisions);
//   gx, gy: centered differences of a's luma at the point;
//   kPanIterations times: r = luma of b read bilinearly (clamped to the image) at (px + dx, py + dy)
//   − luma of a;
//     sums Sxx, Sxy, Syy, Sxr, Syr; det = Sxx Syy − Sxy²;
//     det > kPanDetRatio (Sxx + Syy)²: (dx, dy) −= (Syy Sxr − Sxy Syr, Sxx Syr − Sxy Sxr) / det,
//     otherwise the estimate is not reliable (image without texture);
//   reliable: the last det was valid and |(dx, dy)| < kPanMaxShift.
// (dx, dy) is the displacement of a's content toward b, in image pixels.
//
// Use (from_middle and estimated in the warp, outside keep poses): s the instant of the read flow, 1/2 for
// RIFE's middle flow, t for a flow estimated at the output's instant (Motion::at_instant: DistilDRBA, which
// the warp receives with the center image as a, and RIFE estimated directly at t). The read flow f (4 planes,
// pixels of the motion window) is replaced by g = (−s dx / sx, −s dy / sy, (1 − s) dx / sx, (1 − s) dy / sy)
// when the estimate is reliable, max |f| < kPanFlowLimit and max |f − g| < kPanAgreement; then, even without
// a reliable estimate, d the point's displacement,
//   w = smoothstep(kSlowFadeLo, kSlowFadeHi, |d|);
//   logit(m) = w · (fitted law of spec/warp.h, or estimated mask as is) + (1 − w) · ln((1 − t) / t)
// (linear cross-fade, weight 1 − t, under half a pixel; at t = 1/2, ln is 0 and the mask is brought toward
// 1/2). Keep poses (spec/poses.h) is not touched; the poses DistilDRBA keeps by itself stay out of the
// cross-fade as soon as they move by more than two pixels, and their flow does not follow the pair's
// translation.
#pragma once

#include "kernels/spec/fp_off_begin.h"  // IWYU pragma: keep

namespace kirari::kernels {

inline constexpr int kPanGrid = 32;
inline constexpr int kPanIterations = 3;
inline constexpr float kPanLumaR = 0.2126F;
inline constexpr float kPanLumaG = 0.7152F;
inline constexpr float kPanLumaB = 0.0722F;
inline constexpr float kPanDetRatio = 1e-6F;
inline constexpr float kPanMaxShift = 8.0F;
inline constexpr float kPanFlowLimit = 2.0F;
inline constexpr float kPanAgreement = 1.0F;
inline constexpr float kSlowFadeLo = 0.5F;
inline constexpr float kSlowFadeHi = 2.0F;

// Estimate of a pair: displacement (image px) and reliability.
struct PanEstimate {
  float dx = 0.0F;
  float dy = 0.0F;
  bool sure = false;
};

// Point i (0 … kPanGrid − 1) of the grid over a length n.
constexpr int pan_point(int i, int n) {
  const int m = n / 12 > 4 ? n / 12 : 4;
  return m + (i * (n - 2 * m)) / kPanGrid;
}

// smoothstep(kSlowFadeLo, kSlowFadeHi, d): weight of the fitted law against the cross-fade.
constexpr float slow_fade_weight(float d) {
  float s = (d - kSlowFadeLo) / (kSlowFadeHi - kSlowFadeLo);
  s = s < 0.0F ? 0.0F : (s > 1.0F ? 1.0F : s);
  return s * s * (3.0F - 2.0F * s);
}

}  // namespace kirari::kernels

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
