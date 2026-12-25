// Fused TemporalFix under Vulkan (kernels/spec/tfix_fused.h, docs/temporalfix.md): what the kernels of a window
// share, each for one support, apart from the blend. What a flow moves is sampled by the texture units, zeros
// outside, in the images that the encoder made (gpu/vulkan/backend/nets/tfix/frames.h); the rest, X_b, Y_b,
// what the head reads and writes, is in the engine's zone, at binding 0 (kernels::TfixLayout). Reference:
// kernels/ref/tfix_fused.h.
#ifndef KIRARI_TFIX_FUSED_GLSL
#define KIRARI_TFIX_FUSED_GLSL

#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_16bit_storage : require

const int kSupports = 6;
const int kCentre = 3;  // the frame between them
const int kY = 11;      // outputs of a block
const float kTime[kSupports] =
    float[kSupports](-1.0, -0.66650390625, -0.333251953125, 0.333251953125, 0.66650390625, 1.0);

layout(push_constant) uniform Shape {
  int height;  // the network
  int width;
  int support;  // of this launch
  int level;    // the glue: 1 or 2
  uint x[3];    // TfixLayout, in halves
  uint y[3];
  uint conf_in;  // of the support
  uint moved;
  uint conf_out;
  int lh[3];
  int lw[3];
  int yh[3];
  int yw[3];
} s;

layout(std430, binding = 0) buffer Zone { float16_t v[]; } zone;
layout(std430, binding = 0) buffer ZonePairs { uvec2 v[]; } zone_pairs;
layout(std430, binding = 0) writeonly buffer ZoneBlocks { uvec4 v[]; } zone_blocks;

// The Conv inputs stored per pixel (kernels::tfix_layout): X_b at bit b, the head's at bit 3, or as its own
// kernel takes it. In planes otherwise.
layout(constant_id = 0) const uint kHwc = 0u;
const uint kOwnHead = 16u;     // kernels::kTfixOwnHead
const uint kOwnEntries = 32u;  // kernels::kTfixOwnEntries

// --- Inputs of the Convs ---

// From a point to the next one, when stored per pixel.
uint pitch_of(int channels) {
  return uint((channels + 15) / 16 * 16);
}

// Where the input `bit` of `channels` starts for a support, `first` being that of the six.
uint support_at(uint bit, uint first, int channels, uint plane) {
  return first + uint(s.support) * plane * ((kHwc >> bit & 1u) != 0u ? pitch_of(channels) : uint(channels));
}

// The point i of an input that starts at `first`: its channels by twos, zeros after the last one, which a Conv
// per pixel reads too.
void store_point(uint bit, uint first, uint i, uint plane, int channels, uint pairs[16]) {
  if ((kHwc >> bit & 1u) != 0u) {
    const uint blocks = pitch_of(channels) / 8u;
    [[unroll]] for (uint q = 0u; q < 4u; ++q) {
      if (q < blocks) {
        zone_blocks.v[first / 8u + i * blocks + q] =
            uvec4(pairs[4u * q], pairs[4u * q + 1u], pairs[4u * q + 2u], pairs[4u * q + 3u]);
      }
    }
    return;
  }
  [[unroll]] for (int c = 0; c < 26; ++c)
    if (c < channels) zone.v[first + uint(c) * plane + i] = float16_t(unpackHalf2x16(pairs[c / 2])[c % 2]);
}

// The flow that block b was given for the support, at the point i of its level: channels 24 and 25 of X_b.
vec2 given_flow(int b, uint i, uint plane) {
  const uint first = support_at(uint(b), s.x[b], 26, plane);
  if ((kHwc >> uint(b) & 1u) != 0u) return unpackHalf2x16(zone_pairs.v[first / 4u + i * 8u + 6u].x);
  return vec2(zone.v[first + 24u * plane + i], zone.v[first + 25u * plane + i]);
}

// --- Between points ---

// The half-pixel Resize of the graph, from `from` points to `to`: the point p falls between two of the former,
// the last one repeated.
struct Between {
  ivec2 first, next;
  vec2 t;
};

Between between(ivec2 p, ivec2 from, ivec2 to) {
  const vec2 at = clamp((vec2(p) + 0.5) * (vec2(from) / vec2(to)) - 0.5, vec2(0.0), vec2(from - 1));
  Between b;
  b.first = ivec2(at);
  b.next = min(b.first + 1, from - 1);
  b.t = at - vec2(b.first);
  return b;
}

// Where the texture units find the same in an image of `from` texels, its last ones repeated.
vec2 enlarged(ivec2 p, ivec2 from, ivec2 to) {
  return clamp((vec2(p) + 0.5) * (vec2(from) / vec2(to)), vec2(0.5), vec2(from) - 0.5);
}

// A position in an image of this size: any one from which a fetch has only zeros is kept close to it.
vec2 near_image(vec2 at, ivec2 size) {
  return clamp(at, vec2(-1.0), vec2(size) + 1.0);
}

#endif  // KIRARI_TFIX_FUSED_GLSL
