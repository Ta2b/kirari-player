// Contract of the backward warp by flow and of the blend of two images at instant t: the basis of Fast and of
// the S3 scheduling (motion at the source, warp and blend at the output). Tests:
// tests/unit/kernels/warp_test.cpp.
#pragma once

#include <array>
#include <cstdint>

#include "kernels/spec/fp_off_begin.h"  // IWYU pragma: keep

namespace kirari::kernels {

// The filter that reads the warped images (RIFE's final warp: the end of fused RIFE and the warp of the
// motion variant; the flow and the mask are still read bilinearly): bilinear like the graph's GridSample, or
// optionally Catmull-Rom (Keys, a = −0.5: 4 × 4 points in FP32, position brought into the image and points
// repeated at the edge like the bilinear, output clamped to the minimum and maximum of the four central
// points: the cubic's overshoot on a sharp line is cut, but the super-whites and negatives that the chain
// only clamps at quantization pass as on the source images).
enum class RifeWarp : std::uint8_t { Bilinear, CatmullRom };

// The Catmull-Rom weights of points −1, 0, 1, 2 for a fraction t in [0, 1); their sum is 1.
template <typename T>
constexpr std::array<T, 4> catmull_rom_weights(T t) {
  const T t2 = t * t;
  const T t3 = t2 * t;
  return {T(-0.5) * t3 + t2 - T(0.5) * t, T(1.5) * t3 - T(2.5) * t2 + T(1),
          T(-1.5) * t3 + T(2) * t2 + T(0.5) * t, T(0.5) * t3 - T(0.5) * t2};
}

// Rectangle of the image in a larger plane (the window of RIFE's padded tensors).
struct Window {
  int x = 0;
  int y = 0;
  int width = 0;
  int height = 0;
};

// Bilinear sample of a w × h plane at (x, y), pixel centers at integers:
//   x, y clamped to [0, w − 1] × [0, h − 1] (clamped edges; NaN gives 0, like fmaxf);
//   x0 = trunc(x), x1 = min(x0 + 1, w − 1), fx = x − x0 (likewise in y);
//   top = p(x0, y0)(1 − fx) + p(x1, y0) fx; bottom = p(x0, y1)(1 − fx) + p(x1, y1) fx;
//   value = top (1 − fy) + bottom fy.
// In a window, the same coordinates are relative to its corner.

// The motion: 4 displacement planes (f0x, f0y, f1x, f1y), in window pixels, from the instant toward a and
// toward b; and a mask, weight of a in [0, 1]. For pixel (x, y) of a w × h image (often larger than the fw ×
// fh window):
//   sx = w / fw, sy = h / fh; u = (x + 0.5) / sx − 0.5, v = (y + 0.5) / sy − 0.5;
//   a read at (x + sx f0x(u, v), y + sy f0y(u, v)), b at (x + sx f1x(u, v), y + sy f1y(u, v));
//   output = a m + b (1 − m), m = mask(u, v).

// Any instant t from the motion estimated at the middle of the pair (exactly t = 1/2: motion and mask as they
// are). Otherwise each point goes in a straight line:
//   (u2, v2) = (u, v) − ((1 − t) f0 + t f1)(u, v): where the point seen at t was at the middle;
//   d = f1(u2, v2) − f0(u2, v2); toward a: −t d; toward b: (1 − t) d;
//   mm = clamp(mask(u2, v2), ε, 1 − ε);
//   logit(m) = A logit(mm) + B ln((1 − t) / t) + C.
// A = 1 and C = 0: RIFE's mask at the middle is kept as it is, and only the instant shifts it (B, RIFE's
// slope fitted on real pairs). The law thus returns the mask itself at t = 1/2, without a jump between 0.499
// and 0.5, and it is symmetric (swapping a and b, t and 1 − t, mm and 1 − mm returns 1 − m). The former one
// (A = 0.285, C = 0.170) flattened the mask: a pixel RIFE gave to b stayed half a's, cross-faded. Measured on
// 42 pairs of Re:Zero animated on ones, instants 1/3 and 2/3 between sources i and i + 3, against the true
// image: +0.15 dB on the image, +0.28 dB in the occlusions, worst block unchanged.
inline constexpr float kBlendLawA = 1.0F;
inline constexpr float kBlendLawB = 2.591F;
inline constexpr float kBlendLawC = 0.0F;
inline constexpr float kMaskEpsilon = 1e-4F;

// Below this maximal motion, measured at 720p and scaled to the height RIFE works at, a single RIFE pass
// serves the whole pair (warp_blend_at at the other instants). A quality-for-time trade-off (an inherited
// value), said in the Interpolation panel beyond ×2. "A single RIFE pass per calm pair" in
// docs/interpolation.md gives its loss with RIFE 4.22 lite (−0.26 dB on average, −8.04 dB at worst) and its
// gain (4.2 ms per pass saved at 1080p); RIFE 4.25 remains to be measured.
inline constexpr float kSingleRunMotion720 = 15.0F;

// "Maximal" motion of a pair: the 99.9th percentile of the per-point displacements (the largest of the four
// flow planes), not the absolute maximum that one outlier point would be enough to raise. Histogram of
// kFlowBins bins of kFlowBinStep pixels; the last one takes all the rest. The three implementations (ref,
// GLSL, CUDA) count the same bins, as integers: same result.
inline constexpr int kFlowBins = 256;
inline constexpr float kFlowBinStep = 0.25F;
inline constexpr double kFlowPercentile = 0.999;

// The bin of a displacement (NaN counts as 0).
constexpr int flow_bin(float magnitude) {
  if (!(magnitude > 0.0F)) return 0;
  const float scaled = magnitude / kFlowBinStep;
  return scaled >= static_cast<float>(kFlowBins - 1) ? kFlowBins - 1 : static_cast<int>(scaled);
}

// The percentile of the `points` displacements counted in `bins`: lower edge of the bin that holds it. No
// point: 0.
inline float flow_percentile(const unsigned int* bins, unsigned long long points) {
  if (points == 0) return 0.0F;
  auto rank = static_cast<unsigned long long>(static_cast<double>(points) * kFlowPercentile);
  if (static_cast<double>(rank) < static_cast<double>(points) * kFlowPercentile) ++rank;
  if (rank == 0) rank = 1;
  unsigned long long seen = 0;
  for (int i = 0; i < kFlowBins; ++i) {
    seen += bins[i];
    if (seen >= rank) return static_cast<float>(i) * kFlowBinStep;
  }
  return static_cast<float>(kFlowBins - 1) * kFlowBinStep;
}

constexpr float single_run_motion(int rife_height) {
  return kSingleRunMotion720 * static_cast<float>(rife_height) / 720.0F;
}

}  // namespace kirari::kernels

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
