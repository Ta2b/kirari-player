// The index of a motion in GMFSS Fortuna Union's splatting (kernels/spec/gmfss.h): for each pixel, the sources
// that reach it and their weights, so that the sums read their sources instead of adding to each pixel by
// atomics. The first contributions to a pixel have a place each, the next ones follow each other. Same index
// as the CUDA backend's (gpu/nvidia/nets/gmfss/splat.cu), without its sums apart for the pixels that thousands
// of sources reach: they keep the first kFollowed.
#ifndef KIRARI_GMFSS_INDEX_GLSL
#define KIRARI_GMFSS_INDEX_GLSL
#include "kirari_kernels_spec.glsl"

const uint kListed = KIRARI_GMFSS_LISTED, kFollowed = KIRARI_GMFSS_FOLLOWED;

// Where a source goes: between four pixels, and the share of each.
struct Landing {
  bool inside;
  ivec2 first;  // the pixel at the top left
  vec2 before;  // the shares of its column and of its row
  vec2 after;   // of the next ones
  float factor;
};

// motion: along x, along y, and the metric, for an instant of 1; s: the instant of the side.
Landing land(ivec2 at, vec3 motion, float s, ivec2 size) {
  Landing to = Landing(false, ivec2(0), vec2(0.0), vec2(0.0), 0.0);
  const vec2 place = vec2(at) + s * motion.xy;
  if (!(place.x > -1.0 && place.y > -1.0 && place.x < float(size.x) && place.y < float(size.y))) return to;
  to.inside = true;
  to.first = ivec2(floor(place));
  to.before = vec2(to.first + 1) - place;
  to.after = place - vec2(to.first);
  // NaN: the lower bound, like fmaxf.
  const float metric =
      motion.z > -KIRARI_GMFSS_METRIC_LIMIT ? min(motion.z, KIRARI_GMFSS_METRIC_LIMIT) : -KIRARI_GMFSS_METRIC_LIMIT;
  to.factor = exp2(s * metric * 1.4426950408889634);
  return to;
}

#endif
