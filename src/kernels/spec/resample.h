// Contract of separable resampling: kernels, taps, positions, edges and pass order. The weight tables follow
// zimg's compute_filter (Spline36, bilinear, chroma offsets); Area integrates the pixel's footprint exactly.
// Tests: tests/unit/kernels/resample_test.cpp.
#pragma once

#include "kernels/spec/color.h"
#include "kernels/spec/fp_off_begin.h"  // IWYU pragma: keep

namespace kirari::kernels {

enum class Filter : std::uint8_t {
  Spline36,  // upscaling chain and the chain's chroma (resize.Spline36)
  Bilinear,  // RIFE's chroma (resize.Bilinear from rife_cuda.py)
  Area,      // downscaling only: exact mean over the output pixel's footprint
};

// Dimensions of a chain image: even, in [2, kMaxDimension]. An odd or out-of-range dimension is refused. The
// 4:2:0 chroma planes (w/2, h/2) may be odd.
inline constexpr int kMaxDimension = 16384;

constexpr bool valid_frame_dimension(int n) {
  return n >= 2 && n <= kMaxDimension && n % 2 == 0;
}

constexpr bool valid_plane_dimension(int n) {
  return n >= 1 && n <= kMaxDimension;
}

// Spline36 kernel, support 3.
constexpr double spline36(double x) {
  x = x < 0.0 ? -x : x;
  if (x < 1.0) return ((13.0 / 11.0 * x - 453.0 / 209.0) * x - 3.0 / 209.0) * x + 1.0;
  if (x < 2.0) {
    x -= 1.0;
    return ((-6.0 / 11.0 * x + 270.0 / 209.0) * x - 156.0 / 209.0) * x;
  }
  if (x < 3.0) {
    x -= 2.0;
    return ((1.0 / 11.0 * x - 45.0 / 209.0) * x + 26.0 / 209.0) * x;
  }
  return 0.0;
}

// Triangle kernel, support 1.
constexpr double bilinear(double x) {
  x = x < 0.0 ? -x : x;
  return x < 1.0 ? 1.0 - x : 0.0;
}

// Support of the kernel, in source pixels at scale 1. Area has no kernel: its footprint is src / dst source
// pixels.
constexpr double support(Filter f) {
  switch (f) {
    case Filter::Spline36:
      return 3.0;
    case Filter::Bilinear:
      return 1.0;
    case Filter::Area:
      return 0.0;
  }
  return 0.0;
}

// Weight table, computed in double then stored in float (zimg's compute_filter):
//   scale = dst / src, step = min(scale, 1): the kernel stretches by 1/scale when downscaling;
//   taps = max(ceil(support / step) × 2, 1);
//   pos(i) = (i + 0.5) / scale + shift: center of output i in the source grid;
//   begin(i) = floor(pos − taps / 2 + 0.5) + 0.5: center of the first tap;
//   start(i) = begin − 0.5; w(i, j) = f((begin + j − pos) × step), normalized to a sum of 1.
// Area: footprint [i × src / dst, (i + 1) × src / dst]; a source pixel's weight is its overlap length divided
// by the footprint's; missing taps are 0. Edges: the source index goes through mirror_index before reading.
// Application: float sum, from j = 0 to taps − 1, from 0; horizontal pass, then vertical; float intermediate
// between the passes, nothing is clamped before the final quantization.

// Mirror by half-sample symmetry (the edge is repeated), then clamp (kernels.cu mirr): −1 → 0, n → n − 1.
constexpr int mirror_index(int i, int n) {
  i = i < 0 ? -i - 1 : i;
  i = i >= n ? 2 * n - 1 - i : i;
  if (i < 0) return 0;
  return i >= n ? n - 1 : i;
}

// Chroma offset, in source plane pixels, added to pos(i) (zimg convention).
struct ChromaShift {
  double x = 0.0;
  double y = 0.0;
};

// 4:2:0 to the luma grid.
constexpr ChromaShift chroma_shift_up(Siting s) {
  return {.x = s == Siting::Center ? 0.0 : 0.25, .y = s == Siting::TopLeft ? 0.25 : 0.0};
}

// Luma grid to 4:2:0.
constexpr ChromaShift chroma_shift_down(Siting s) {
  return {.x = s == Siting::Center ? 0.0 : -0.5, .y = s == Siting::TopLeft ? -0.5 : 0.0};
}

// 4:2:0 ingestion: the raw chroma (container units) goes horizontally then vertically, then the matrix
// applies pixel by pixel (k_uv_h, k_v_f32, k_pre_combine). 4:2:0 output: the matrix applies pixel by pixel, Y
// is quantized right away, normalized Cb and Cr go horizontally then vertically, then are quantized
// (k_post_matrix, k_h_f32, k_uv_v_store). 4:4:4: matrix only, without resampling.
inline constexpr Filter kChainChromaFilter = Filter::Spline36;

}  // namespace kirari::kernels

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
