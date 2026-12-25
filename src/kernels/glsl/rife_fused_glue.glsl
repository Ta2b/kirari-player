// The input of a block of fused RIFE, shared by rife_fused_glue (X_k in memory) and by rife_fused_glue_conv and
// rife_fused_glue_matrix (X_k on the fly, in the block's first Conv): the images and their encodings warped by the
// flow so far and the instant, then, past the first block, the mask and the eight attributes that the block before
// found and the flow, in pixels of X_k. The block's input Resize averages four points of the image, or takes
// the only one at full size; the flow and the warps are sampled at each of these points. Included after
// tensor.glsl; KIRARI_SAMPLED_AT: the binding of the first of the ten sampled images.
#ifndef KIRARI_RIFE_FUSED_GLUE_GLSL
#define KIRARI_RIFE_FUSED_GLUE_GLSL

layout(constant_id = 1) const uint REDUCE = 1;  // the block's input Resize

layout(std430, binding = 0) readonly buffer Input { KIRARI_TENSOR v[]; } input_planes;  // the instant (plane 6)

#define KIRARI_IMAGES_AT KIRARI_SAMPLED_AT
#include "rife_fused_images.glsl"
#define KIRARI_FLOWS_AT KIRARI_SAMPLED_AT + 4
#include "rife_fused_flow.glsl"
// What block k-1 found, at the size of its flow: the mask and attributes 0 to 2, 3 to 6, then 7.
layout(binding = KIRARI_SAMPLED_AT + 7) uniform sampler2D found_first;
layout(binding = KIRARI_SAMPLED_AT + 8) uniform sampler2D found_second;
layout(binding = KIRARI_SAMPLED_AT + 9) uniform sampler2D found_last;

layout(push_constant) uniform Push {
  uint height;
  uint width;
  uint out_height;
  uint out_width;
} pc;

// Without a flow, before the first block, one sample where the four points meet is their mean.
const uint POINTS = REDUCE > 1u && TABLES > 0u ? 4u : 1u;

// The centre of point o of X_k in the image, in pixels: where its four points meet, or that of the only one.
vec2 x_centre(uvec2 o) {
  return (vec2(o) + 0.5) * float(REDUCE);
}

vec2 x_point(vec2 centre, uint t) {
  return POINTS == 1u ? centre : centre + vec2(t & 1u, t >> 1u) - 0.5;
}

float x_instant() {
  return float(input_planes.v[6u * pc.height * pc.width]);  // the same everywhere
}

// Channels 0 to 13 and 24 to 27.
struct Motion {
  vec3 color_a;
  vec3 color_b;
  vec4 encoding_a;
  vec4 encoding_b;
  vec4 flow;
};

Motion motion_at(uvec2 o) {
  const vec2 centre = x_centre(o);
  Motion sum = Motion(vec3(0.0), vec3(0.0), vec4(0.0), vec4(0.0), vec4(0.0));
  // All the flows first, which the warps wait for once.
  vec4 flow[4];
  [[unroll]] for (uint t = 0u; t < POINTS; ++t) flow[t] = flow_at(x_point(centre, t));
  [[unroll]] for (uint t = 0u; t < POINTS; ++t) {
    const vec2 a = x_point(centre, t) + flow[t].xy;
    const vec2 b = x_point(centre, t) + flow[t].zw;
    sum.color_a += textureLod(colors_a, a, 0.0).rgb;
    sum.color_b += textureLod(colors_b, b, 0.0).rgb;
    sum.encoding_a += textureLod(encoding_a, a, 0.0);
    sum.encoding_b += textureLod(encoding_b, b, 0.0);
    sum.flow += flow[t];
  }
  const float norm = 1.0 / float(POINTS);
  sum.color_a *= norm;
  sum.color_b *= norm;
  sum.encoding_a *= norm;
  sum.encoding_b *= norm;
  sum.flow *= norm / float(REDUCE);
  return sum;
}

// Channels 15 (the mask) and 16 to 23 (the attributes).
struct Found {
  float mask;
  vec4 first;
  vec4 second;
};

Found found_at(uvec2 o) {
  // Block k-1 left them at 1/8, 1/4 or 1/2 of the image. On a table twice as coarse as X_k, the four points
  // fall between the same texels: one sample at their middle is their mean. On one of the size of X_k, they
  // surround a texel, and each is read.
  const uint scale = 16u >> TABLES;
  const uint points = scale > REDUCE ? 1u : POINTS;
  const vec2 centre = x_centre(o);
  vec4 a = vec4(0.0), b = vec4(0.0);
  float c = 0.0;
  [[unroll]] for (uint t = 0u; t < points; ++t) {
    const vec2 at = (points == 1u ? centre : x_point(centre, t)) / float(scale);
    a += textureLod(found_first, at, 0.0);
    b += textureLod(found_second, at, 0.0);
    c += textureLod(found_last, at, 0.0).r;
  }
  const float norm = 1.0 / float(points);
  return Found(a.x * norm, vec4(a.yzw, b.x) * norm, vec4(b.yzw, c) * norm);
}

// Channels 0 to 13 in FP16 pairs.
void warp_pairs(Motion m, out uint w[7]) {
  w = uint[7](packHalf2x16(m.color_a.rg), packHalf2x16(vec2(m.color_a.b, m.color_b.r)),
              packHalf2x16(m.color_b.gb), packHalf2x16(m.encoding_a.xy), packHalf2x16(m.encoding_a.zw),
              packHalf2x16(m.encoding_b.xy), packHalf2x16(m.encoding_b.zw));
}

// The 28 channels in FP16 pairs.
void x_words(Motion m, float instant, Found f, out uint w[14]) {
  uint warps[7];
  warp_pairs(m, warps);
  [[unroll]] for (uint k = 0u; k < 7u; ++k) w[k] = warps[k];
  w[7] = packHalf2x16(vec2(instant, f.mask));
  w[8] = packHalf2x16(f.first.xy);
  w[9] = packHalf2x16(f.first.zw);
  w[10] = packHalf2x16(f.second.xy);
  w[11] = packHalf2x16(f.second.zw);
  w[12] = packHalf2x16(m.flow.xy);
  w[13] = packHalf2x16(m.flow.zw);
}

void x_pairs(uvec2 o, out uint w[14]) {
  const Motion m = motion_at(o);
  const Found f = found_at(o);
  x_words(m, x_instant(), f, w);
}

#endif  // KIRARI_RIFE_FUSED_GLUE_GLSL
