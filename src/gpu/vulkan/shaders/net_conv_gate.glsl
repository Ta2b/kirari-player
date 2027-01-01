// SPAN's end-of-block gate computed by the Conv before it: output = activation(W1·v + b1) × (v + r), v being
// the outputs of the Conv, rounded to float16 like the tensor that they replace (net/conv_gate.h). Shared by
// net_conv_matrix_wino.glsl and net_conv_lane_wino.glsl, which bind r to res.
#ifndef KIRARI_NET_CONV_GATE_GLSL
#define KIRARI_NET_CONV_GATE_GLSL

layout(constant_id = 36) const uint GATE = 0;   // 1: the gate follows
layout(constant_id = 37) const uint G_ACT = 0;  // its activation, like constants 25 to 28
layout(constant_id = 38) const float G_ALPHA = 0.0;
layout(constant_id = 39) const float G_LO = 0.0;
layout(constant_id = 40) const float G_HI = 0.0;

// Two outputs rounded to float16, saturated like to_half: the packed instructions of a card do two values at
// once. A NaN becomes the lower bound.
f16vec2 saturated_pair(vec2 v, float low) { return clamp(f16vec2(v), f16vec2(low), f16vec2(65504.0)); }

// The activation of two sums W1·v + b1. tanh through one exponential instead of two: exact to 1e-7 near 0, in
// absolute, enough for a factor. Beyond 10 it is 1 in float, and further its exponential would overflow, which
// GLSL leaves undefined.
vec2 gate_factors(f16vec2 sums) {
  if (G_ACT == kActTanh) return 1.0 - 2.0 / (exp2(2.8853900817779268 * vec2(min(sums, f16vec2(10.0)))) + 1.0);
  const vec2 x = vec2(sums);
  return vec2(net_activate(G_ACT, x.x, G_ALPHA, G_LO, G_HI, 0.0),
              net_activate(G_ACT, x.y, G_ALPHA, G_LO, G_HI, 0.0));
}
#endif  // KIRARI_NET_CONV_GATE_GLSL
