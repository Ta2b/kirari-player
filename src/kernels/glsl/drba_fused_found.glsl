// What block 2 of fused DistilDRBA found at the points of its input, a quarter of the images: its flow, in pixels there,
// and its mask before the sigmoid. In two tables that its last layer fills on cooperative matrices
// (drba_fused_found_matrix.comp), or still in Y, as the block stores it without them.
#ifndef KIRARI_DRBA_FUSED_FOUND_GLSL
#define KIRARI_DRBA_FUSED_FOUND_GLSL

layout(constant_id = 0) const uint PHASES = 0;  // 1: Y

// The flow of a point in four halves, x and y towards the middle image, then towards the other one; the masks.
layout(std430, binding = 0) readonly buffer Flows { uvec2 v[]; } flows;
layout(std430, binding = 0) readonly buffer Y { uint v[]; } y;
layout(std430, binding = 1) readonly buffer Masks { uint v[]; } masks;

struct Found {
  vec4 flow;
  float mask;
};
// At the point p of size.
Found found_at(ivec2 p, ivec2 size) {
  const uvec2 at = uvec2(p);
  if (PHASES == 0u) {
    const uint i = at.y * uint(size.x) + at.x;
    const uvec2 v = flows.v[i];
    return Found(vec4(unpackHalf2x16(v.x), unpackHalf2x16(v.y)), unpackHalf2x16(masks.v[i / 2u] >> 16u * (i % 2u)).x);
  }
  // The eighty values of a pixel of F, half of Y, follow each other: by pixel of Y, by phase of the DepthToSpace, by
  // value (net/head_split.h, output_by_phase).
  const uvec2 pixel = at / 2u % 2u, phase = at % 2u;
  const uint of_f = at.y / 4u * (uint(size.x) / 4u) + at.x / 4u;
  const uint i = 80u * of_f + 20u * (2u * pixel.y + pixel.x) + 5u * (2u * phase.y + phase.x);
  const vec2 a = unpackHalf2x16(y.v[i / 2u]), b = unpackHalf2x16(y.v[i / 2u + 1u]), c = unpackHalf2x16(y.v[i / 2u + 2u]);
  const bool odd = i % 2u == 1u;
  return Found(mix(vec4(a, b), vec4(a.y, b, c.x), bvec4(odd)), mix(c.x, c.y, odd));
}

#endif  // KIRARI_DRBA_FUSED_FOUND_GLSL
