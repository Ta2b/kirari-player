// The contributions to a pixel, read back from the index of a motion (gmfss_index.glsl) by the kernels that
// sum them: bindings 0 to 3.
#ifndef KIRARI_GMFSS_REACHED_GLSL
#define KIRARI_GMFSS_REACHED_GLSL
#include "gmfss_index.glsl"

layout(std430, binding = 0) readonly buffer Counts { uint v[]; } counts;
layout(std430, binding = 1) readonly buffer Listed { uvec2 v[]; } listed;
layout(std430, binding = 2) readonly buffer Heads { uint v[]; } heads;
layout(std430, binding = 3) readonly buffer Chained { uvec2 v[]; } chained;

struct Contribution {
  uint source;
  float weight;
};

uint reaching(uint pixel) {
  return min(counts.v[pixel], kFollowed);
}

// The contribution of rank `rank` to `pixel`, one of `pixels`. To be asked for in order: node carries the
// chain from one to the next.
Contribution contribution(uint pixels, uint pixel, uint rank, inout uint node) {
  if (rank < kListed) {
    const uvec2 entry = listed.v[rank * pixels + pixel];
    return Contribution(entry.x, uintBitsToFloat(entry.y));
  }
  if (rank == kListed) node = heads.v[pixel];
  const uvec2 entry = chained.v[node];
  const uint source = node / 4u;
  node = entry.x;
  return Contribution(source, uintBitsToFloat(entry.y));
}

float normalized_by(float weight) {
  return 1.0 / (weight + KIRARI_GMFSS_NORMALIZE_EPSILON);
}

#endif
