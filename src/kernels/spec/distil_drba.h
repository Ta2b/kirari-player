// Contract of real-time DistilDRBA: a three-image RIFE (routineLife1/DistilDRBA, MIT) trained to imitate
// DRBA, exported as a single graph by tools/drba/export_distil_drba.py.
//
// Taken from DistilDRBA, infer.py and models/vfi.py:
//   image img1 is the center; the instant tau in [0.5, 1.5] is read between the middle of the pair
//   (img0, img1) and that of the pair (img1, img2), tau = 1 being img1 itself;
//   the head of the stream repeats img0 (I0, I0, I1), the end repeats img2 (I0, I1, I1);
//   a scene cut is not interpolated.
// The network sets each pixel's instant from the motion on both sides of img1: a character animated on twos
// holds its pose while the background slides.
#pragma once

#include "kernels/spec/fp_off_begin.h"  // IWYU pragma: keep

namespace kirari::kernels {

// The graph, inputs in order:
//   "pair01", 1 × 7 × ph × pw: rife_input(img0, img1, u), in 7 planes (RIFE v2);
//   "pair12", 1 × 7 × ph × pw: rife_input(img1, img2, u);
// with u = tau / 2, in ]0, 1[ like the instant rife_input accepts. Output "out", 1 × 3 × ph × pw, cropped by
// rife_crop. Planes padded like RIFE's, to a multiple of kDrbaAlign (rife_geometry): block 0 reads them at
// 1/16 and halves them twice. "H" and "W" are set by the player before the engine is built.
inline constexpr int kDistilDrbaInputPlanes = 7;
inline constexpr int kDrbaAlign = 64;

// The network call for instant t in ]0, 1[ between images a and b (a then b): centered on a (img0 = the image
// before a, img1 = a, img2 = b) before the middle, on b (img0 = a, img1 = b, img2 = the image after b) from
// the middle on, like infer.py's windows [idx − 0.5, idx + 0.5).
struct DrbaCall {
  bool on_b = false;  // centered on b: img2 is the image after b
  float u = 0.75F;    // plane 6 of both inputs, tau / 2
};

constexpr DrbaCall drba_call(float t) {
  if (t < 0.5F) return {.on_b = false, .u = (1.0F + t) / 2.0F};
  return {.on_b = true, .u = t / 2.0F};
}

}  // namespace kirari::kernels

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
