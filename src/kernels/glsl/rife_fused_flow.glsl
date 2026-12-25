// The flow so far of fused RIFE at any point of the image. The blocks leave it at the size where they found it,
// in three tables at 1/8, 1/4 and 1/2 of the image (gpu/vulkan/backend/nets/rife/textures.h), each the sum of
// the flows of the blocks of its reduction, in its own pixels: three samples at most, whatever the number of
// blocks. A texture unit blends the four texels around a point at weights in 256ths: exact here, where a pixel
// is a sixteenth of the smallest table's texel from its neighbours. KIRARI_FLOWS_AT: the binding of the first
// table.
#ifndef KIRARI_RIFE_FUSED_FLOW_GLSL
#define KIRARI_RIFE_FUSED_FLOW_GLSL

// The tables that hold something: the first ones; none before the first block.
layout(constant_id = 2) const uint TABLES = 1;

layout(binding = KIRARI_FLOWS_AT) uniform sampler2D flows_eighth;
layout(binding = KIRARI_FLOWS_AT + 1) uniform sampler2D flows_quarter;
layout(binding = KIRARI_FLOWS_AT + 2) uniform sampler2D flows_half;

// In pixels of the image, towards A (x, y) then towards B, at a point given in pixels too (centres at .5).
vec4 flow_at(vec2 at) {
  if (TABLES == 0u) return vec4(0.0);
  vec4 flow = textureLod(flows_eighth, at * 0.125, 0.0) * 8.0;
  if (TABLES > 1u) flow += textureLod(flows_quarter, at * 0.25, 0.0) * 4.0;
  if (TABLES > 2u) flow += textureLod(flows_half, at * 0.5, 0.0) * 2.0;
  return flow;
}

#endif  // KIRARI_RIFE_FUSED_FLOW_GLSL
