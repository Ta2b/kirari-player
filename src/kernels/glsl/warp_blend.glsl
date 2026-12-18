// Backward warp by flow and blend of two images at instant t: the basis of Fast and of the S3 scheduling. At
// exactly t = 1/2, the motion and mask estimated by RIFE as they are; otherwise each point follows the
// straight line of the motion and the fitted blend law. Keep poses (keep_poses): each pixel's instant is set
// from the motion at the middle of the previous pair (kernels/spec/poses.h), then follows the same path.
// Contract: kernels/spec/warp.h; reference: kernels/ref/warp.cpp (warp_blend, warp_blend_at,
// warp_blend_poses). The body of warp_blend.comp (output into a tensor) and of warp_blend_ring.comp (output
// into the ring slot, KIRARI_WARP_RING), included after tensor.glsl.
#ifndef KIRARI_WARP_BLEND_GLSL
#define KIRARI_WARP_BLEND_GLSL

#include "kirari_kernels_spec.glsl"
#include "common.glsl"
#include "half.glsl"

layout(local_size_x = 16, local_size_y = 16) in;

// 1: images a and b read with Catmull-Rom (spec/warp.h: RifeWarp), the flow and the mask staying bilinear.
layout(constant_id = 0) const uint CUBIC = 0;

layout(std430, binding = 0) restrict readonly buffer ImageA { KIRARI_TENSOR v[]; } a;
layout(std430, binding = 1) restrict readonly buffer ImageB { KIRARI_TENSOR v[]; } b;
layout(std430, binding = 2) restrict readonly buffer Flow { KIRARI_TENSOR v[]; } flow;  // f0x, f0y, f1x, f1y
layout(std430, binding = 3) restrict readonly buffer Mask { KIRARI_TENSOR v[]; } mask;  // weight of a
#ifdef KIRARI_WARP_RING
// The ring slot through its R16G16B16A16_UNORM view, like ring_store (written after the buffers).
#define KIRARI_WARP_PREVIOUS 4
#define KIRARI_WARP_PARAMS 5
#define KIRARI_WARP_PAN 6
layout(binding = 7, rgba16) uniform writeonly image2D slot;
#else
layout(std430, binding = 4) writeonly buffer Blend { KIRARI_TENSOR v[]; } dst;
#define KIRARI_WARP_PREVIOUS 5
#define KIRARI_WARP_PARAMS 6
#define KIRARI_WARP_PAN 7
#endif
// Motion at the middle of the previous pair, same planes and same window; only read with keep_poses and
// has_previous (otherwise the flow is bound in its place).
layout(std430, binding = KIRARI_WARP_PREVIOUS) readonly buffer Previous { KIRARI_TENSOR v[]; } previous;
// The instant, a parameter word rewritten from one execution to the next without re-recording.
layout(std430, binding = KIRARI_WARP_PARAMS) readonly buffer Params { float t; } params;
// Overall motion of the pair (pan_global.comp, spec/warp_pan.h): dx, dy, 1 if reliable; only read with
// pan_lock (otherwise the instant is bound in its place).
layout(std430, binding = KIRARI_WARP_PAN) readonly buffer Pan { float v[]; } pan;

layout(push_constant) uniform Push {
  uint width;  // images a, b and output
  uint height;
  uint flow_width;  // motion planes, often padded
  uint flow_height;
  uint area_x;  // window of the image in the motion planes
  uint area_y;
  uint area_width;
  uint area_height;
  uint keep_poses;    // 1: keep poses
  uint has_previous;  // 0: previous pair held, without motion
  uint pan_lock;      // 1: overall motion (spec/warp_pan.h), outside keep poses
  uint at_instant;    // 1: flow and mask of instant t (DistilDRBA, direct RIFE), read as they are
} pc;

// The four neighbors of a bilinear read and its fractions (spec/warp.h): coordinates clamped to the window
// (NaN gives 0), x0 = trunc(x), x1 = min(x0 + 1, w − 1).
struct Taps {
  uint i00;
  uint i10;
  uint i01;
  uint i11;
  float fx;
  float fy;
};

Taps taps_in(uint stride, uint x0w, uint y0w, uint w, uint h, float x, float y) {
  x = bounded(x, 0.0, float(w - 1u));
  y = bounded(y, 0.0, float(h - 1u));
  uint x0 = uint(x);
  uint y0 = uint(y);
  uint x1 = min(x0 + 1u, w - 1u);
  uint y1 = min(y0 + 1u, h - 1u);
  uint r0 = (y0w + y0) * stride + x0w;
  uint r1 = (y0w + y1) * stride + x0w;
  return Taps(r0 + x0, r0 + x1, r1 + x0, r1 + x1, x - float(x0), y - float(y0));
}

float bilinear(float p00, float p10, float p01, float p11, Taps t) {
  precise float top = p00 * (1.0 - t.fx) + p10 * t.fx;
  precise float bottom = p01 * (1.0 - t.fx) + p11 * t.fx;
  precise float value = top * (1.0 - t.fy) + bottom * t.fy;
  return value;
}

// The neighbors of a point (u, v) of the motion window, relative to its corner: computed once for all the
// planes read at the same point (like sample_n under CUDA; same result as plane by plane).
Taps motion_taps(float u, float v) {
  return taps_in(pc.flow_width, pc.area_x, pc.area_y, pc.area_width, pc.area_height, u, v);
}

// The four motion planes (f0x, f0y, f1x, f1y) at neighbors t.
vec4 flow_at(Taps t) {
  uint plane = pc.flow_width * pc.flow_height;
  vec4 at;
  for (uint c = 0u; c < 4u; ++c) {
    uint base = c * plane;
    at[c] = bilinear(float(flow.v[base + t.i00]), float(flow.v[base + t.i10]), float(flow.v[base + t.i01]),
                     float(flow.v[base + t.i11]), t);
  }
  return at;
}

// The mask (weight of a) at neighbors t.
float mask_at(Taps t) {
  return bilinear(float(mask.v[t.i00]), float(mask.v[t.i10]), float(mask.v[t.i01]), float(mask.v[t.i11]), t);
}

// Point (x, y) of plane c of a or b, unclamped.
float image_texel(bool from_a, uint index) {
  return from_a ? float(a.v[index]) : float(b.v[index]);
}

// Catmull-Rom (ref::catmull_rom_at): position clamped to the image, points repeated at the edge, output
// clamped to the four central points.
vec4 catmull_rom(float t) {
  float t2 = t * t;
  float t3 = t2 * t;
  return vec4(-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t,
              0.5 * t3 - 0.5 * t2);
}

float image_cubic(bool from_a, uint c, float x, float y) {
  x = bounded(x, 0.0, float(pc.width - 1u));
  y = bounded(y, 0.0, float(pc.height - 1u));
  int x0 = int(x);
  int y0 = int(y);
  vec4 wx = catmull_rom(x - float(x0));
  vec4 wy = catmull_rom(y - float(y0));
  uint base = c * pc.width * pc.height;
  precise float sum = 0.0;
  float lo = 3.4e38;
  float hi = -3.4e38;
  for (int j = 0; j < 4; ++j) {
    uint row_at = base + uint(clamp(y0 - 1 + j, 0, int(pc.height) - 1)) * pc.width;
    precise float row = 0.0;
    for (int i = 0; i < 4; ++i) {
      float v = image_texel(from_a, row_at + uint(clamp(x0 - 1 + i, 0, int(pc.width) - 1)));
      row += v * wx[i];
      if ((i == 1 || i == 2) && (j == 1 || j == 2)) {
        lo = min(lo, v);
        hi = max(hi, v);
      }
    }
    sum += row * wy[j];
  }
  return min(max(sum, lo), hi);
}

float image_at(bool from_a, uint c, float x, float y) {
  if (CUBIC == 1u) return image_cubic(from_a, c, x, y);
  Taps t = taps_in(pc.width, 0u, 0u, pc.width, pc.height, x, y);
  uint base = c * pc.width * pc.height;
  if (from_a) return bilinear(float(a.v[base + t.i00]), float(a.v[base + t.i10]), float(a.v[base + t.i01]),
                              float(a.v[base + t.i11]), t);
  return bilinear(float(b.v[base + t.i00]), float(b.v[base + t.i10]), float(b.v[base + t.i01]),
                  float(b.v[base + t.i11]), t);
}

// Planes first to first + count − 1 (count ≤ 4) of the previous pair's motion at point (u, v), read like
// flow_at.
vec4 previous_at(uint first, uint count, float u, float v) {
  Taps t = motion_taps(u, v);
  uint plane = pc.flow_width * pc.flow_height;
  vec4 at = vec4(0.0);
  for (uint k = 0u; k < count; ++k) {
    uint base = (first + k) * plane;
    at[k] = bilinear(float(previous.v[base + t.i00]), float(previous.v[base + t.i10]),
                     float(previous.v[base + t.i01]), float(previous.v[base + t.i11]), t);
  }
  return at;
}

// The pixel (u, v)'s set instant for keeping poses (keeping_poses in ref/warp.cpp): the pair's displacement,
// the previous pair's one traced back to the same point, and pose_time (spec/poses.h). at_uv: the motion read
// at (u, v), the same at each iteration.
float pose_time_at(float u, float v, float t, vec4 at_uv) {
  float tp = t;
  for (int k = 0; k < KIRARI_POSE_ITERATIONS; ++k) {
    precise float u2 = u - ((1.0 - tp) * at_uv.x + tp * at_uv.z);
    precise float v2 = v - ((1.0 - tp) * at_uv.y + tp * at_uv.w);
    vec4 at2 = flow_at(motion_taps(u2, v2));
    precise float dx = at2.z - at2.x;
    precise float dy = at2.w - at2.y;
    float before = 0.0;
    if (pc.has_previous != 0u) {
      precise float ax = u - tp * dx;
      precise float ay = v - tp * dy;
      float qx = ax;
      float qy = ay;
      for (int step = 0; step < 2; ++step) {
        vec4 back = previous_at(2u, 2u, qx, qy);
        precise float nx = ax - back.x;
        precise float ny = ay - back.y;
        qx = nx;
        qy = ny;
      }
      vec4 at_q = previous_at(0u, 4u, qx, qy);
      precise float px = at_q.z - at_q.x;
      precise float py = at_q.w - at_q.y;
      before = sqrt(px * px + py * py);
    }
    precise float now = sqrt(dx * dx + dy * dy);
    precise float r = (before + KIRARI_POSE_EPSILON) / (before + now + 2.0 * KIRARI_POSE_EPSILON);
    precise float timed = t < 0.5 ? 2.0 * t * r : 1.0 - 2.0 * (1.0 - t) * r;
    tp = bounded(timed, KIRARI_POSE_TIME_LIMIT, 1.0 - KIRARI_POSE_TIME_LIMIT);
  }
  return tp;
}

// Displacements toward a (xy) and toward b (zw), and weight of a, at point (u, v) of the motion.
struct Displacement {
  vec4 to;
  float weight;
};

// The overall motion: the read flow f replaced by the pair's translation at the flow's instant (the middle,
// or t with at_instant), in window pixels, where it is small and close to it (spec/warp_pan.h). pan_lock
// outside keep poses: the cross-fade under half a pixel; the flow is only replaced if the estimate is
// reliable (pan.v[2]).
bool pan_on() {
  return pc.pan_lock != 0u && pc.keep_poses == 0u;
}

vec4 pan_flow(vec4 f) {
  float sx = float(pc.width) / float(pc.area_width);
  float sy = float(pc.height) / float(pc.area_height);
  if (pan.v[2] < 0.5) return f;
  float s = pc.at_instant != 0u ? params.t : 0.5;
  vec4 g = vec4(-s * pan.v[0] / sx, -s * pan.v[1] / sy, (1.0 - s) * pan.v[0] / sx, (1.0 - s) * pan.v[1] / sy);
  vec4 af = abs(f);
  vec4 ae = abs(f - g);
  float m = max(max(af.x, af.y), max(af.z, af.w));
  float e = max(max(ae.x, ae.y), max(ae.z, ae.w));
  return (m < KIRARI_PAN_FLOW_LIMIT && e < KIRARI_PAN_AGREEMENT) ? g : f;
}

float slow_fade(float d) {
  return smoothstep(KIRARI_SLOW_FADE_LO, KIRARI_SLOW_FADE_HI, d);
}

Displacement estimated(vec4 at_uv, Taps uv, float t) {
  float weight = mask_at(uv);
  if (pan_on()) {  // under half a pixel, the mask slides toward the cross-fade (ln((1 − t) / t), zero at t =
                   // 1/2)
    float mm = bounded(weight, KIRARI_MASK_EPSILON, 1.0 - KIRARI_MASK_EPSILON);
    float w = slow_fade(length(at_uv.zw - at_uv.xy));
    precise float z = w * log(mm / (1.0 - mm)) + (1.0 - w) * log((1.0 - t) / t);
    weight = 1.0 / (1.0 + exp(-z));
  }
  return Displacement(at_uv, weight);
}

// Another instant from the middle motion: where the point seen at t was at the middle, its motion from there,
// and the law logit(m) = A logit(mm) + B ln((1 − t) / t) + C. at_uv: the motion read at (u, v).
Displacement from_middle(float u, float v, float t, vec4 at_uv) {
  precise float u2 = u - ((1.0 - t) * at_uv.x + t * at_uv.z);
  precise float v2 = v - ((1.0 - t) * at_uv.y + t * at_uv.w);
  Taps at = motion_taps(u2, v2);
  vec4 at2 = flow_at(at);
  bool on = pan_on();
  if (on) at2 = pan_flow(at2);
  precise float tx = at2.z - at2.x;
  precise float ty = at2.w - at2.y;
  float mm = bounded(mask_at(at), KIRARI_MASK_EPSILON, 1.0 - KIRARI_MASK_EPSILON);
  precise float z =
      KIRARI_BLEND_LAW_A * log(mm / (1.0 - mm)) + KIRARI_BLEND_LAW_B * log((1.0 - t) / t) + KIRARI_BLEND_LAW_C;
  if (on) {
    float w = slow_fade(sqrt(tx * tx + ty * ty));
    z = w * z + (1.0 - w) * log((1.0 - t) / t);
  }
  precise float weight = 1.0 / (1.0 + exp(-z));
  return Displacement(vec4(-t * tx, -t * ty, (1.0 - t) * tx, (1.0 - t) * ty), weight);
}


void main() {
  uint x = gl_GlobalInvocationID.x;
  uint y = gl_GlobalInvocationID.y;
  if (x >= pc.width || y >= pc.height) return;
  // Where the pixel falls in the motion grid, centers aligned.
  precise float sx = float(pc.width) / float(pc.area_width);
  precise float sy = float(pc.height) / float(pc.area_height);
  precise float u = (float(x) + 0.5) / sx - 0.5;
  precise float v = (float(y) + 0.5) / sy - 0.5;
  // The motion at (u, v), read once for the poses, the blend and the middle instant.
  Taps uv = motion_taps(u, v);
  vec4 at_uv = flow_at(uv);
  Displacement d;
  if (pc.keep_poses != 0u) {
    d = from_middle(u, v, pose_time_at(u, v, params.t, at_uv), at_uv);
  } else {
    if (pan_on()) at_uv = pan_flow(at_uv);
    d = params.t == 0.5 || pc.at_instant != 0u ? estimated(at_uv, uv, params.t)
                                               : from_middle(u, v, params.t, at_uv);
  }
  precise float ax = float(x) + sx * d.to.x;
  precise float ay = float(y) + sy * d.to.y;
  precise float bx = float(x) + sx * d.to.z;
  precise float by = float(y) + sy * d.to.w;
  vec3 rgb;
  for (uint c = 0u; c < 3u; ++c) {
    float va = image_at(true, c, ax, ay);
    float vb = image_at(false, c, bx, by);
    precise float mixed = va * d.weight + vb * (1.0 - d.weight);
    rgb[c] = mixed;
  }
#ifdef KIRARI_WARP_RING
  // The code write_ring would write from the output tensor, bit for bit: the value rounded to the tensor's
  // precision (float16: half_rounded), then unorm16 (ring_store.comp), written code / 65535, which the UNORM
  // view returns exactly.
  vec4 codes = vec4(1.0);
  for (uint c = 0u; c < 3u; ++c) {
#ifdef KIRARI_TENSOR_F16
    float stored = half_rounded(rgb[c]);
#else
    float stored = rgb[c];
#endif
    codes[c] = float(unorm16(stored)) / KIRARI_UNORM16_MAX;
  }
  imageStore(slot, ivec2(x, y), codes);
#else
  uint plane = pc.width * pc.height;
  for (uint c = 0u; c < 3u; ++c) dst.v[c * plane + y * pc.width + x] = KIRARI_TENSOR(rgb[c]);
#endif
}

#endif  // KIRARI_WARP_BLEND_GLSL
