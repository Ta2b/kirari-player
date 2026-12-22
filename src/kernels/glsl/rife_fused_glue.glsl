// The input glue of a block k ≥ 1 of fused RIFE (28 channels of X_k), shared by rife_fused_glue (X_k in
// memory) and rife_fused_glue_conv (X_k on the fly, in the block's first Conv): accumulated flow of blocks 0
// to k-1 (DepthToSpace and Resize ×d read on the fly, on the Y stored by phase), warp of the images and their
// encodings, instant, mask and attributes of block k-1, then the block's input Resize (2 × 2 mean, or nothing
// at d = 1). The flow and the warp are only evaluated on the pixels this mean reads. Included after
// tensor.glsl and rife_fused.glsl.
#ifndef KIRARI_RIFE_FUSED_GLUE_GLSL
#define KIRARI_RIFE_FUSED_GLUE_GLSL

// The block, fixed when the pipeline is created: sources read (1 to 4), input Resize, output Resize factor of
// each source. The loops unroll, each source's buffer and the divisions resolve.
layout(constant_id = 1) const uint FLOWS = 1;
layout(constant_id = 2) const uint REDUCE = 1;
layout(constant_id = 3) const uint SCALE0 = 1;
layout(constant_id = 4) const uint SCALE1 = 1;
layout(constant_id = 5) const uint SCALE2 = 1;
layout(constant_id = 6) const uint SCALE3 = 1;

layout(std430, binding = 0) readonly buffer Input { KIRARI_TENSOR v[]; } input_planes;  // the instant (plane 6)
// The warp sources stored per pixel (rife_fused_pack.comp): image n at word n · h · w + pixel.
layout(std430, binding = 1) readonly buffer Sources { uvec4 v[]; } sources;
// The Y outputs of blocks 0 to 3, stored by phase by their network (kRifeYHalves, nets/rife/fused_engine.h:
// 64 values per pixel of Y, 16 per DepthToSpace phase), in 16- and 8-byte words (same buffers); an absent
// source is bound to Y_0, never read.
layout(std430, binding = 3) readonly buffer Y0 { uvec4 v[]; } y0;
layout(std430, binding = 4) readonly buffer Y1 { uvec4 v[]; } y1;
layout(std430, binding = 5) readonly buffer Y2 { uvec4 v[]; } y2;
layout(std430, binding = 6) readonly buffer Y3 { uvec4 v[]; } y3;
layout(std430, binding = 3) readonly buffer Y0Pairs { uvec2 v[]; } y0_pairs;
layout(std430, binding = 4) readonly buffer Y1Pairs { uvec2 v[]; } y1_pairs;
layout(std430, binding = 5) readonly buffer Y2Pairs { uvec2 v[]; } y2_pairs;
layout(std430, binding = 6) readonly buffer Y3Pairs { uvec2 v[]; } y3_pairs;

layout(push_constant) uniform Push {
  uint height;
  uint width;
  uint reduce;
  uint out_height;
  uint out_width;
  uint flows;    // sources 0 to flows-1: 1 to 4
  uvec4 yh;      // height of each Y
  uvec4 yw;      // width
  uvec4 scale;   // output Resize factor of each block
} pc;

uint scale_of(uint s) {
  return s == 0u ? SCALE0 : s == 1u ? SCALE1 : s == 2u ? SCALE2 : SCALE3;
}

uvec2 y_pair(uint s, uint i) {
  if (s == 0u) return y0_pairs.v[i];
  if (s == 1u) return y1_pairs.v[i];
  if (s == 2u) return y2_pairs.v[i];
  return y3_pairs.v[i];
}

uvec4 y_quad(uint s, uint i) {
  if (s == 0u) return y0.v[i];
  if (s == 1u) return y1.v[i];
  if (s == 2u) return y2.v[i];
  return y3.v[i];
}

// DepthToSpace (CRD, 2): Z[c][Y][X] = Y[4c + 2 (Y & 1) + (X & 1)][Y >> 1][X >> 1], i.e. phase 2 (Y & 1) + (X
// & 1) of pixel (Y >> 1, X >> 1) of Y. That one is stored at pixel (Y >> 2, X >> 2) of F, spatial phase 2 ((Y
// >> 1) & 1) + ((X >> 1) & 1): in values, 256 per pixel of F, 64 per pixel of Y and 16 per phase.
uint z_slot(uint s, uint zy, uint zx) {
  const uint f = (zy >> 2u) * (pc.yw[s] >> 1u) + (zx >> 2u);
  const uint spatial = 2u * ((zy >> 1u) & 1u) + ((zx >> 1u) & 1u);
  return ((f * 4u + spatial) * 4u + 2u * (zy & 1u) + (zx & 1u)) * 16u;
}

// Channels 0 to 3 of Z (the flow) at a point.
vec4 z_flow(uint s, uint zy, uint zx) {
  uvec2 w = y_pair(s, z_slot(s, zy, zx) / 4u);
  return vec4(unpackHalf2x16(w.x), unpackHalf2x16(w.y));
}

// Channels 4 to 12 of Z (mask and attributes) at a point.
void z_rest(uint s, uint zy, uint zx, out float r[9]) {
  uint slot = z_slot(s, zy, zx);
  uvec2 a = y_pair(s, slot / 4u + 1u);
  uvec4 b = y_quad(s, slot / 8u + 1u);
  vec2 v0 = unpackHalf2x16(a.x), v1 = unpackHalf2x16(a.y), v2 = unpackHalf2x16(b.x), v3 = unpackHalf2x16(b.y),
       v4 = unpackHalf2x16(b.z);
  r = float[9](v0.x, v0.y, v1.x, v1.y, v2.x, v2.y, v3.x, v3.y, v4.x);
}

// Channel 4 of Z (the mask) at a point.
float z_mask(uint s, uint zy, uint zx) {
  return unpackHalf2x16(y_pair(s, z_slot(s, zy, zx) / 4u + 1u).x).x;
}

// Channels 5 to 12 of Z (attributes) at a point.
void z_attributes(uint s, uint zy, uint zx, out float r[8]) {
  uint slot = z_slot(s, zy, zx);
  uvec2 a = y_pair(s, slot / 4u + 1u);
  uvec4 b = y_quad(s, slot / 8u + 1u);
  vec2 v0 = unpackHalf2x16(a.x), v1 = unpackHalf2x16(a.y), v2 = unpackHalf2x16(b.x), v3 = unpackHalf2x16(b.y),
       v4 = unpackHalf2x16(b.z);
  r = float[8](v0.y, v1.x, v1.y, v2.x, v2.y, v3.x, v3.y, v4.x);
}

// Half-pixel bilinear Resize ×scale of Z (channel c) at full-resolution pixel (px, py), rounded to FP16.
struct Enlarge {
  uint y0;
  uint x0;
  uint y1;
  uint x1;
  float wy;
  float wx;
};

Enlarge enlarge_at(uint s, uint px, uint py) {
  uint zh = 2u * pc.yh[s];
  uint zw = 2u * pc.yw[s];
  float inv = 1.0 / float(scale_of(s));
  precise float sy = (float(py) + 0.5) * inv - 0.5;
  precise float sx = (float(px) + 0.5) * inv - 0.5;
  sy = min(max(sy, 0.0), float(zh - 1u));
  sx = min(max(sx, 0.0), float(zw - 1u));
  Enlarge e;
  e.y0 = uint(sy);
  e.x0 = uint(sx);
  e.y1 = min(e.y0 + 1u, zh - 1u);
  e.x1 = min(e.x0 + 1u, zw - 1u);
  e.wy = sy - float(e.y0);
  e.wx = sx - float(e.x0);
  return e;
}

// The flow of source s at the full-resolution pixel (Resize of Z), each channel rounded to FP16.
vec4 enlarged_flow(uint s, Enlarge e) {
  vec4 a = z_flow(s, e.y0, e.x0), b = z_flow(s, e.y0, e.x1), d = z_flow(s, e.y1, e.x0), f = z_flow(s, e.y1, e.x1);
  vec4 r;
  [[unroll]] for (uint k = 0u; k < 4u; ++k) r[k] = rounded(bilinear_blend(a[k], b[k], d[k], f[k], e.wx, e.wy));
  return r;
}

// Texel (x, y) of image n and of its encoding: its 7 channels.
void source_texel(uint n, uint x, uint y, out float v[7]) {
  uvec4 w = sources.v[n * pc.height * pc.width + y * pc.width + x];
  vec2 a = unpackHalf2x16(w.x), b = unpackHalf2x16(w.y), c = unpackHalf2x16(w.z), d = unpackHalf2x16(w.w);
  v = float[7](a.x, a.y, b.x, b.y, c.x, c.y, d.x);
}

// The accumulated flow at full-resolution point (px, py): FP16 sums of each block, multiplied by its Resize's
// scale.
void flow_at(uint px, uint py, out float fl[4]) {
  {
    vec4 z = enlarged_flow(0u, enlarge_at(0u, px, py));
    [[unroll]] for (uint k = 0u; k < 4u; ++k) fl[k] = z[k] * float(SCALE0);
  }
  [[unroll]] for (uint s = 1u; s < 4u; ++s) {
    if (s >= FLOWS) break;
    vec4 z = enlarged_flow(s, enlarge_at(s, px, py));
    [[unroll]] for (uint k = 0u; k < 4u; ++k) {
      precise float sum = fl[k] + z[k] * float(scale_of(s));
      fl[k] = rounded(sum);
    }
  }
}

// Channels 0 to 13 of X_k: the warp of both images (7 channels each: 3 of the image, 4 of the encoding).
void warped(uint px, uint py, float fl[4], out float v[14]) {
  [[unroll]] for (uint n = 0u; n < 2u; ++n) {
    FusedTap tap = pixel_tap(px, py, fl[2u * n], fl[2u * n + 1u], pc.width, pc.height);
    float a[7], b[7], d[7], f[7];
    source_texel(n, tap.x0, tap.y0, a);
    source_texel(n, tap.x1, tap.y0, b);
    source_texel(n, tap.x0, tap.y1, d);
    source_texel(n, tap.x1, tap.y1, f);
    [[unroll]] for (uint ch = 0u; ch < 7u; ++ch) {
      uint dst = ch >= 3u ? 6u + 4u * n + ch - 3u : 3u * n + ch;
      v[dst] = rounded(bilinear_blend(a[ch], b[ch], d[ch], f[ch], tap.wx, tap.wy));
    }
  }
}

// The instant (channel 14) at point (px, py): plane 6 of the input.
float instant(uint px, uint py) {
  return float(input_planes.v[6u * pc.height * pc.width + py * pc.width + px]);
}

// The 28 channels of X_k at full-resolution point (px, py), each rounded to FP16 like a graph output: one of
// the points the block's input Resize averages.
void x_point(uint px, uint py, out float v[28]) {
  float fl[4];
  flow_at(px, py, fl);
  float w[14];
  warped(px, py, fl, w);
  [[unroll]] for (uint k = 0u; k < 14u; ++k) v[k] = w[k];
  v[14] = instant(px, py);
  // Mask and attributes of the last block computed.
  {
    uint last = FLOWS - 1u;
    Enlarge e = enlarge_at(last, px, py);
    float a[9], b[9], d[9], f[9];
    z_rest(last, e.y0, e.x0, a);
    z_rest(last, e.y0, e.x1, b);
    z_rest(last, e.y1, e.x0, d);
    z_rest(last, e.y1, e.x1, f);
    [[unroll]] for (uint k = 0u; k < 9u; ++k) v[15u + k] = rounded(bilinear_blend(a[k], b[k], d[k], f[k], e.wx, e.wy));
  }
  float flow_scale = 1.0 / float(REDUCE);
  [[unroll]] for (uint k = 0u; k < 4u; ++k) v[24u + k] = rounded(fl[k] * flow_scale);
}

// The two halves of x_point, for a glue that only holds half of X at a time (same values): channels 0 to 15
// (warps, instant, mask) and channels 24 to 27 (accumulated flow × 1 / REDUCE) ...
void x_motion(uint px, uint py, out float v[16], out float flow[4]) {
  float fl[4];
  flow_at(px, py, fl);
  float w[14];
  warped(px, py, fl, w);
  [[unroll]] for (uint k = 0u; k < 14u; ++k) v[k] = w[k];
  v[14] = instant(px, py);
  const uint last = FLOWS - 1u;
  const Enlarge e = enlarge_at(last, px, py);
  v[15] = rounded(bilinear_blend(z_mask(last, e.y0, e.x0), z_mask(last, e.y0, e.x1), z_mask(last, e.y1, e.x0),
                       z_mask(last, e.y1, e.x1), e.wx, e.wy));
  float flow_scale = 1.0 / float(REDUCE);
  [[unroll]] for (uint k = 0u; k < 4u; ++k) flow[k] = rounded(fl[k] * flow_scale);
}

// ... then channels 16 to 23 (attributes of the last block).
void x_attributes(uint px, uint py, out float v[8]) {
  const uint last = FLOWS - 1u;
  const Enlarge e = enlarge_at(last, px, py);
  float a[8], b[8], d[8], f[8];
  z_attributes(last, e.y0, e.x0, a);
  z_attributes(last, e.y0, e.x1, b);
  z_attributes(last, e.y1, e.x0, d);
  z_attributes(last, e.y1, e.x1, f);
  [[unroll]] for (uint k = 0u; k < 8u; ++k) v[k] = rounded(bilinear_blend(a[k], b[k], d[k], f[k], e.wx, e.wy));
}

// Point t (0 to 3, columns then rows) that the input Resize reads for output (ox, oy).
uvec2 x_tap(uint ox, uint oy, uint t) {
  uint base = REDUCE > 1u ? REDUCE / 2u - 1u : 0u;
  return uvec2(REDUCE * ox + base + (t & 1u), REDUCE * oy + base + (t >> 1u));
}

// The 28 channels of X_k at point (ox, oy) of its grid: the mean of the full-resolution points the block's
// input Resize reads, summed in point order.
void x_at(uint ox, uint oy, out float acc[28]) {
  uint taps = REDUCE > 1u ? 4u : 1u;
  [[unroll]] for (uint c = 0u; c < 28u; ++c) acc[c] = 0.0;
  for (uint t = 0u; t < taps; ++t) {
    uvec2 p = x_tap(ox, oy, t);
    float v[28];
    x_point(p.x, p.y, v);
    [[unroll]] for (uint c = 0u; c < 28u; ++c) acc[c] += v[c];
  }
  float norm = 1.0 / float(taps);
  [[unroll]] for (uint c = 0u; c < 28u; ++c) acc[c] *= norm;
}

#endif  // KIRARI_RIFE_FUSED_GLUE_GLSL
