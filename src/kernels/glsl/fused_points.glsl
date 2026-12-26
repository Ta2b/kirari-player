// The points of the image that a pixel of a block's input stands for, in the glues of fused RIFE and of the IFNet of
// GMFSS: the block's input Resize averages the four pixels around its centre, or takes the only one at full size.
// Included after rife_fused_flow.glsl (TABLES).
#ifndef KIRARI_FUSED_POINTS_GLSL
#define KIRARI_FUSED_POINTS_GLSL

layout(constant_id = 1) const uint REDUCE = 1;  // the block's input Resize

// Without a flow, before the first block, one sample where the four points meet is their mean.
const uint POINTS = REDUCE > 1u && TABLES > 0u ? 4u : 1u;

// The centre of point o of X_k in the image, in pixels: where its four points meet, or that of the only one.
vec2 x_centre(uvec2 o) {
  return (vec2(o) + 0.5) * float(REDUCE);
}

vec2 x_point(vec2 centre, uint t) {
  return POINTS == 1u ? centre : centre + vec2(t & 1u, t >> 1u) - 0.5;
}

#endif  // KIRARI_FUSED_POINTS_GLSL
