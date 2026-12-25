// What a block of fused RIFE leaves to the glues after it, one pixel at a time, in images that they sample
// (rife_fused_glue.glsl, gpu/vulkan/backend/nets/rife/textures.h): its flow, in the table of its reduction,
// then its mask and its eight attributes, which the next glue alone reads. KIRARI_TABLES_AT: the binding of
// the first of the four images; ADD: the caller's constant.
#ifndef KIRARI_RIFE_FUSED_TABLES_GLSL
#define KIRARI_RIFE_FUSED_TABLES_GLSL

#include "half.glsl"

layout(rgba16f, binding = KIRARI_TABLES_AT) uniform image2D flow_table;
layout(rgba16f, binding = KIRARI_TABLES_AT + 1) writeonly uniform image2D found_first;
layout(rgba16f, binding = KIRARI_TABLES_AT + 2) writeonly uniform image2D found_second;
layout(r32ui, binding = KIRARI_TABLES_AT + 3) writeonly uniform uimage2D found_last;  // sampled as RG16F

// The flow of the table at a pixel, once this one is added to it (ADD). Rounded here: how a store rounds is the
// driver's business.
vec4 whole_flow(ivec2 at, vec4 flow) {
  if (ADD == 0u) return flow;
  flow += imageLoad(flow_table, at);
  return vec4(half_rounded(flow.x), half_rounded(flow.y), half_rounded(flow.z), half_rounded(flow.w));
}

// a and b: the 13 channels of Z at pixel at (flow, mask, attributes) in FP16 pairs, then three zeros.
void store_tables(ivec2 at, uvec4 a, uvec4 b) {
  imageStore(flow_table, at, whole_flow(at, vec4(unpackHalf2x16(a.x), unpackHalf2x16(a.y))));
  imageStore(found_first, at, vec4(unpackHalf2x16(a.z), unpackHalf2x16(a.w)));
  imageStore(found_second, at, vec4(unpackHalf2x16(b.x), unpackHalf2x16(b.y)));
  imageStore(found_last, at, uvec4(b.z & 0xFFFFu, 0u, 0u, 0u));
}

#endif  // KIRARI_RIFE_FUSED_TABLES_GLSL
