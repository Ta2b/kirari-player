// The warp sources of fused RIFE, stored per pixel by rife_fused_pack.comp: the two images of the pair, each in
// its slot (gpu/image_ring.h), at word slot · h · w + pixel. Included after the push constants, pc, which hold
// height, width and first, the slot of image A.
#ifndef KIRARI_RIFE_FUSED_SOURCES_GLSL
#define KIRARI_RIFE_FUSED_SOURCES_GLSL

layout(std430, binding = 1) readonly buffer Sources { uvec4 v[]; } sources;

// Texel (x, y) of image n (0: A, 1: B) and of its encoding: its 7 channels.
void source_texel(uint n, uint x, uint y, out float v[7]) {
  const uvec4 w = sources.v[(((pc.first + n) & 1u) * pc.height + y) * pc.width + x];
  const vec2 a = unpackHalf2x16(w.x), b = unpackHalf2x16(w.y), c = unpackHalf2x16(w.z), d = unpackHalf2x16(w.w);
  v = float[7](a.x, a.y, b.x, b.y, c.x, c.y, d.x);
}

#endif  // KIRARI_RIFE_FUSED_SOURCES_GLSL
