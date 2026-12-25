// The input X_k of a block k ≥ 1 of fused DistilDRBA, 109 channels (kernels/spec/drba_fused.h), shared by
// drba_fused_glue (X_k in memory) and drba_fused_glue_conv_matrix (X_k on the fly, in the block's first Conv):
// the three images and their encodings; the middle one and one of the two others warped by the flow that block
// k-1 found; the instant; the mask and the attributes of block k-1, then that flow, in pixels of X_k. The
// texture units do the warps, and the Resize of what block k-1 left at half of the size of X_k. Included after
// tensor.glsl; KIRARI_SAMPLED_AT: the binding of the first of the nineteen sampled images.
#ifndef KIRARI_DRBA_FUSED_GLUE_GLSL
#define KIRARI_DRBA_FUSED_GLUE_GLSL

#include "drba_fused.glsl"
#include "drba_fused_images.glsl"

// 1: new images, whose channels that do not depend on the instant are made too (kDrbaFusedFixedChannels).
layout(constant_id = 0) const uint COLD = 0;

layout(std430, binding = 0) readonly buffer Pair01 { KIRARI_TENSOR v[]; } pair01;  // plane 6: tau / 2

// What block k-1 found (rife_fused_tables.glsl): its flow, then the mask and attributes 0 to 2, 3 to 6 and 7.
layout(binding = KIRARI_SAMPLED_AT + 15) uniform sampler2D flow_table;
layout(binding = KIRARI_SAMPLED_AT + 16) uniform sampler2D found_first;
layout(binding = KIRARI_SAMPLED_AT + 17) uniform sampler2D found_second;
layout(binding = KIRARI_SAMPLED_AT + 18) uniform sampler2D found_last;

layout(push_constant) uniform Push {
  uint height;   // of X_k
  uint width;
  uint instant;  // where plane 6 of pair01 starts
} pc;

// Half of tau, the same everywhere.
float x_half_tau() {
  return float(pair01.v[pc.instant]);
}

// Around a point of X_k, given in pixels, centres at .5: the flow towards the middle image, then towards the
// other one.
vec4 x_flow(vec2 centre) {
  return textureLod(flow_table, centre * 0.5, 0.0) * 2.0;
}

// The mask, then the eight attributes.
float[9] x_found(vec2 centre) {
  const vec4 a = textureLod(found_first, centre * 0.5, 0.0);
  const vec4 b = textureLod(found_second, centre * 0.5, 0.0);
  const float c = textureLod(found_last, centre * 0.5, 0.0).r;
  return float[9](a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c);
}

#endif  // KIRARI_DRBA_FUSED_GLUE_GLSL
