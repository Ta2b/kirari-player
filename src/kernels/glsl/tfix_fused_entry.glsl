// Fused TemporalFix, a point of the input of block 1 or 2 (26 channels at level 4 or 2): the middle frame; the
// support, moved by the flow; the time; what the block before gives (tfix_fused_found.comp), its flow twice as long.
// For the kernels that compute the first Conv of the block with it. KIRARI_IMAGES_AT: the binding of the first of the
// seven images. See tfix_fused.glsl.
#ifndef KIRARI_TFIX_FUSED_ENTRY_GLSL
#define KIRARI_TFIX_FUSED_ENTRY_GLSL

#include "tfix_fused.glsl"

layout(binding = KIRARI_IMAGES_AT) uniform sampler2D found_first;
layout(binding = KIRARI_IMAGES_AT + 1) uniform sampler2D found_second;
layout(binding = KIRARI_IMAGES_AT + 2) uniform sampler2D found_third;
layout(binding = KIRARI_IMAGES_AT + 3) uniform sampler2D centre_colours;
layout(binding = KIRARI_IMAGES_AT + 4) uniform sampler2D centre_traits;
layout(binding = KIRARI_IMAGES_AT + 5) uniform sampler2D support_colours;
layout(binding = KIRARI_IMAGES_AT + 6) uniform sampler2D support_traits;

struct Found {
  vec4 first, second, third;
};
Found found_at(ivec2 p) {
  const ivec2 from = ivec2(s.lw[s.level - 1], s.lh[s.level - 1]), size = ivec2(s.lw[s.level], s.lh[s.level]);
  const vec2 at = enlarged(p, from, size);
  return Found(textureLod(found_first, at, 0.0), textureLod(found_second, at, 0.0), textureLod(found_third, at, 0.0));
}

// The two frames at a point.
struct Seen {
  vec3 centre_colours, support_colours;
  vec4 centre_traits, support_traits;
};
Seen seen_at(ivec2 p, vec2 flow) {
  const vec2 there = near_image(vec2(p) + 0.5 + flow, ivec2(s.lw[s.level], s.lh[s.level]));
  return Seen(texelFetch(centre_colours, p, 0).rgb, textureLod(support_colours, there, 0.0).rgb,
              texelFetch(centre_traits, p, 0), textureLod(support_traits, there, 0.0));
}

// The channels in halves, sixteen from the frames and sixteen from the block before, in the order that the weights take
// (gpu/vulkan/backend/nets/tfix/entry.cpp): the colours then the features of the middle frame and of the support, two
// zeros; the eight attributes, the flow, the time, the mask, four zeros.
void pack_seen(Seen v, out uvec4 low, out uvec4 high) {
  low = uvec4(packHalf2x16(v.centre_colours.rg), packHalf2x16(vec2(v.centre_colours.b, v.support_colours.r)),
              packHalf2x16(v.support_colours.gb), packHalf2x16(v.centre_traits.xy));
  high = uvec4(packHalf2x16(v.centre_traits.zw), packHalf2x16(v.support_traits.xy), packHalf2x16(v.support_traits.zw), 0u);
}
void pack_found(Found f, out uvec4 low, out uvec4 high) {
  low = uvec4(packHalf2x16(vec2(f.first.w, f.second.x)), packHalf2x16(f.second.yz),
              packHalf2x16(vec2(f.second.w, f.third.x)), packHalf2x16(f.third.yz));
  high = uvec4(packHalf2x16(2.0 * f.first.xy), packHalf2x16(vec2(kTime[s.support], f.first.z)), 0u, 0u);
}

#endif  // KIRARI_TFIX_FUSED_ENTRY_GLSL
