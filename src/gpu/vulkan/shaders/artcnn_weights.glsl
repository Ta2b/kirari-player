// ArtCNN in one dispatch (artcnn.comp): its weights, as nets/artcnn/pack.cpp lays them, and its products.
//
// A product takes a word of activations, two channels of a pixel, and adds to the sums of sixteen outputs,
// with a block of four uvec4 of weights, or to those of the four phases, with one uvec4. The sums are in
// float with KIRARI_ARTCNN_DOT2, the paired product of SPV_VALVE_mixed_float_dot_product (v_dot2_f32_f16 of
// Radeon cards), or KIRARI_ARTCNN_F32, the same in ordinary GLSL: a word of weights holds one output and the
// two channels. Without either they are in float16, two by two, the form that every card has: a word holds two
// outputs and one channel.
#ifndef KIRARI_ARTCNN_WEIGHTS_GLSL
#define KIRARI_ARTCNN_WEIGHTS_GLSL

// --- Where they are ---

layout(std430, binding = 2) readonly buffer Weights { uvec4 w[]; } weights;

// By role: the three wide layers, eight points of a block for each word of channels then the bias; the first
// layer, thirteen blocks; the skip, thirteen uvec4 and three of padding.
const uint kWideRun = 8u * kWords, kFirstRun = 13u, kSkipRun = 4u;  // blocks
const uint kWideSize = 4u * kWideRun + 4u;                          // uvec4
const uint kRoleSize = 3u * kWideSize + 4u * (kFirstRun + kSkipRun);
uint wide_weights(uint k) { return role * kRoleSize + k * kWideSize; }
uint first_weights() { return role * kRoleSize + 3u * kWideSize; }
uint skip_weights() { return first_weights() + 4u * kFirstRun; }
// Then by part: the last layer, five columns of six points, eight words each.
const uint kLastRun = 60u;
const uint kLastAt = 2u * kParts * kRoleSize;
uint last_weights() { return kLastAt + part * 4u * kLastRun; }
// Then the borders (artcnn_border.glsl): by role, for each border three blocks for the first layer and three
// uvec4 for the skip; by part, for each border the last layer.
const uint kBorders = 8u, kBorderSize = 15u, kBorderLastSize = 48u;
const uint kBordersAt = kLastAt + kParts * 4u * kLastRun;
const uint kBordersLastAt = kBordersAt + 2u * kParts * kBorders * kBorderSize;
uint border_first(uint i) { return kBordersAt + (role * kBorders + i) * kBorderSize; }
uint border_skip(uint i) { return border_first(i) + 12u; }
uint border_last(uint i) { return kBordersLastAt + (part * kBorders + i) * kBorderLastSize; }

// --- Reading them ahead ---

// A stage reads more weights than the scalar cache of a Radeon card holds: each block then comes from further,
// and a lane would wait for it before each product. A layer reads its run of blocks in order, kAhead products
// before their use, so that these waits overlap. Where a weight takes registers of every lane, 0.
layout(constant_id = 2) const uint kAhead = 0u;  // 3 at most
uvec4 queue[4][4];

void ask(uint from, uint n) {
  [[unroll]] for (uint i = 0u; i < 4u; ++i) queue[n % (kAhead + 1u)][i] = weights.w[from + 4u * n + i];
}
void start_run(uint from) {
  [[unroll]] for (uint n = 0u; n < 3u; ++n)
    if (n < kAhead) ask(from, n);
}
// The block n of a run, all of them taken in order.
uvec4[4] next_block(uint from, uint n, uint run) {
  if (n + kAhead < run) ask(from, n + kAhead);
  return queue[n % (kAhead + 1u)];
}
uvec4[4] block_at(uint at) {
  return uvec4[4](weights.w[at], weights.w[at + 1u], weights.w[at + 2u], weights.w[at + 3u]);
}

// --- Sums and products ---

#if defined(KIRARI_ARTCNN_DOT2) || defined(KIRARI_ARTCNN_F32)

#define sum_t float
const uint kSixteen = 16u, kFour = 4u;  // the sums of sixteen outputs, of the four phases

#ifdef KIRARI_ARTCNN_DOT2
#extension GL_EXT_spirv_intrinsics : require
spirv_instruction(extensions = ["SPV_VALVE_mixed_float_dot_product"], capabilities = [6912], id = 6916)
float fdot2_mix(f16vec2 a, f16vec2 b, float acc);
#else
float fdot2_mix(f16vec2 a, f16vec2 b, float acc) {
  return fma(float(a.x), float(b.x), fma(float(a.y), float(b.y), acc));
}
#endif

void mul16(inout float s[16], f16vec2 x, uvec4 w[4]) {
  [[unroll]] for (uint i = 0u; i < 4u; ++i)
    [[unroll]] for (uint o = 0u; o < 4u; ++o)
      s[4u * i + o] = fdot2_mix(x, unpackFloat2x16(w[i][o]), s[4u * i + o]);
}
void mul4(inout float s[4], f16vec2 x, uvec4 w) {
  [[unroll]] for (uint o = 0u; o < 4u; ++o) s[o] = fdot2_mix(x, unpackFloat2x16(w[o]), s[o]);
}
void bias16(out float s[16], uint at) {
  const uvec4 b[4] = block_at(at);
  [[unroll]] for (uint i = 0u; i < 4u; ++i)
    [[unroll]] for (uint o = 0u; o < 4u; ++o) s[4u * i + o] = uintBitsToFloat(b[i][o]);
}
// The outputs 2i and 2i + 1.
f16vec2 rounded(float s[16], uint i) { return f16vec2(s[2u * i], s[2u * i + 1u]); }
f16vec2 rounded_sum(float s[16], uint i, f16vec2 more) {
  return f16vec2(s[2u * i] + float(more.x), s[2u * i + 1u] + float(more.y));
}
float phase(float s[4], uint i) { return s[i]; }
uvec4 pass4(float s[4]) { return floatBitsToUint(vec4(s[0], s[1], s[2], s[3])); }
void add4(inout float s[4], uvec4 p) {
  [[unroll]] for (uint o = 0u; o < 4u; ++o) s[o] += uintBitsToFloat(p[o]);
}
// The phases 2i and 2i + 1.
f16vec2 rounded(float s[4], uint i) { return f16vec2(s[2u * i], s[2u * i + 1u]); }
void add_rounded(inout float s[4], uvec2 p) {
  [[unroll]] for (uint i = 0u; i < 2u; ++i) {
    const vec2 more = vec2(unpackFloat2x16(p[i]));
    s[2u * i] += more.x;
    s[2u * i + 1u] += more.y;
  }
}

#else

#define sum_t f16vec2
const uint kSixteen = 8u, kFour = 2u;

void mul16(inout f16vec2 s[8], f16vec2 x, uvec4 w[4]) {
  [[unroll]] for (uint i = 0u; i < 2u; ++i)
    [[unroll]] for (uint o = 0u; o < 4u; ++o)
      s[4u * i + o] = fma(x.yy, unpackFloat2x16(w[2u + i][o]), fma(x.xx, unpackFloat2x16(w[i][o]), s[4u * i + o]));
}
void mul4(inout f16vec2 s[2], f16vec2 x, uvec4 w) {
  [[unroll]] for (uint o = 0u; o < 2u; ++o)
    s[o] = fma(x.yy, unpackFloat2x16(w[2u + o]), fma(x.xx, unpackFloat2x16(w[o]), s[o]));
}
void bias16(out f16vec2 s[8], uint at) {
  [[unroll]] for (uint i = 0u; i < 2u; ++i) {
    const uvec4 b = weights.w[at + i];
    [[unroll]] for (uint o = 0u; o < 4u; ++o) s[4u * i + o] = unpackFloat2x16(b[o]);
  }
}
f16vec2 rounded(f16vec2 s[8], uint i) { return s[i]; }
f16vec2 rounded_sum(f16vec2 s[8], uint i, f16vec2 more) { return s[i] + more; }
float phase(f16vec2 s[2], uint i) { return float(s[i >> 1u][i & 1u]); }
uvec4 pass4(f16vec2 s[2]) { return uvec4(packFloat2x16(s[0]), packFloat2x16(s[1]), 0u, 0u); }
void add4(inout f16vec2 s[2], uvec4 p) {
  [[unroll]] for (uint o = 0u; o < 2u; ++o) s[o] += unpackFloat2x16(p[o]);
}
f16vec2 rounded(f16vec2 s[2], uint i) { return s[i]; }
void add_rounded(inout f16vec2 s[2], uvec2 p) { add4(s, uvec4(p, 0u, 0u)); }

#endif

void clear(out sum_t s[kSixteen]) {
  [[unroll]] for (uint o = 0u; o < kSixteen; ++o) s[o] = sum_t(0.0);
}
void clear(out sum_t s[kFour]) {
  [[unroll]] for (uint o = 0u; o < kFour; ++o) s[o] = sum_t(0.0);
}
// a + b and a − b, in their place.
void cross16(inout sum_t a[kSixteen], inout sum_t b[kSixteen]) {
  [[unroll]] for (uint o = 0u; o < kSixteen; ++o) {
    const sum_t v = a[o];
    a[o] = v + b[o];
    b[o] = v - b[o];
  }
}

#endif  // KIRARI_ARTCNN_WEIGHTS_GLSL
