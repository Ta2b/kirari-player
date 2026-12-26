// The IFNet of GMFSS Fortuna Union between its blocks of convolutions (kernels/spec/gmfss.h): what its kernels sample.
// The half images are texels (gmfss_ifnet_texels.comp). What the blocks found stays at the size where they found it,
// each in tables of its own: the flows (rife_fused_flow.glsl), and the masks, which add up as they do.
// KIRARI_SAMPLED_AT: the binding of the first of the eight images; TABLES (constant 2): the blocks before.
#ifndef KIRARI_GMFSS_IFNET_GLSL
#define KIRARI_GMFSS_IFNET_GLSL

layout(binding = KIRARI_SAMPLED_AT) uniform sampler2D image_a;
layout(binding = KIRARI_SAMPLED_AT + 1) uniform sampler2D image_b;
#define KIRARI_FLOWS_AT KIRARI_SAMPLED_AT + 2
#include "rife_fused_flow.glsl"
layout(binding = KIRARI_SAMPLED_AT + 5) uniform sampler2D masks_eighth;
layout(binding = KIRARI_SAMPLED_AT + 6) uniform sampler2D masks_quarter;
layout(binding = KIRARI_SAMPLED_AT + 7) uniform sampler2D masks_half;

// The mask so far, before its sigmoid, at a point of the image given in pixels.
float mask_at(vec2 at) {
  if (TABLES == 0u) return 0.0;
  float mask = textureLod(masks_eighth, at * 0.125, 0.0).r;
  if (TABLES > 1u) mask += textureLod(masks_quarter, at * 0.25, 0.0).r;
  if (TABLES > 2u) mask += textureLod(masks_half, at * 0.5, 0.0).r;
  return mask;
}

#endif  // KIRARI_GMFSS_IFNET_GLSL
