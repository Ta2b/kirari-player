// Full-resolution glue of fused RIFE (kernels/spec/rife_fused.h), shared by the three kernels
// rife_fused_entry, rife_fused_glue and rife_fused_finish: port of the CUDA kernels
// (gpu/nvidia/rife_fused_kernels.cu), formulas and FP16 roundings at the same places, except the warp grid
// (pixel_tap). Reference: kernels/ref/rife_fused.cpp. Included after tensor.glsl.
#ifndef KIRARI_RIFE_FUSED_GLSL
#define KIRARI_RIFE_FUSED_GLSL

#include "half.glsl"

// The FP16 rounding of a graph output (Resize, Mul, Add, Cast, Sigmoid…).
float rounded(float v) {
  return half_rounded(v);
}

// GridSample (aligned corners, repeated edges): the four neighbors and the fractions, from the position in
// pixels. The graph's normalized grid, base + flow × step brought back by (g + 1) / 2 × (n - 1), is exactly x
// + flow: computed this way, in FP32, it goes neither through planes 7 to 10 of RIFE's v1 input, which FP16
// rounds by up to 0.16 px at 1280 wide, nor through the FP16 sums of DistilDRBA's graph.
struct FusedTap {
  uint x0;
  uint x1;
  uint y0;
  uint y1;
  float wx;
  float wy;
};

FusedTap pixel_tap(uint x, uint y, float flow_x, float flow_y, uint w, uint h) {
  precise float ix = float(x) + flow_x;
  precise float iy = float(y) + flow_y;
  ix = min(max(ix, 0.0), float(w - 1u));
  iy = min(max(iy, 0.0), float(h - 1u));
  FusedTap t;
  t.x0 = uint(ix);
  t.y0 = uint(iy);
  t.x1 = min(t.x0 + 1u, w - 1u);
  t.y1 = min(t.y0 + 1u, h - 1u);
  t.wx = ix - float(t.x0);
  t.wy = iy - float(t.y0);
  return t;
}

float mix4(float a, float b, float d, float e, float wx, float wy) {
  precise float top = a * (1.0 - wx) + b * wx;
  precise float bottom = d * (1.0 - wx) + e * wx;
  precise float v = top * (1.0 - wy) + bottom * wy;
  return v;
}

#endif  // KIRARI_RIFE_FUSED_GLSL
