// Native Metal FP16 glue kernels for fused DistilDRBA and fused RIFE on Apple Silicon (M1-M4).
// Matches kirari::kernels::ref::drba_fused and kirari::kernels::ref::rife_fused exactly:
//   - Linear Resize with half-pixel coordinates: src = (dst + 0.5) * (in_size / out_size) - 0.5
//   - DepthToSpace CRD 2x2: y_c = (c * 2 + (oy & 1)) * 2 + (ox & 1)
//   - GridSample aligned corners with clamped (repeated) edges: sx = ox + fx, sy = oy + fy
#include <metal_stdlib>
using namespace metal;

static inline float sample_clamped(device const half* plane, uint h, uint w, float fy, float fx) {
  const float cy = clamp(fy, 0.0f, float(h - 1u));
  const float cx = clamp(fx, 0.0f, float(w - 1u));
  const int y0 = int(floor(cy));
  const int x0 = int(floor(cx));
  const int y1 = min(y0 + 1, int(h - 1u));
  const int x1 = min(x0 + 1, int(w - 1u));
  const float wy = cy - float(y0);
  const float wx = cx - float(x0);
  const float v00 = float(plane[uint(y0) * w + uint(x0)]);
  const float v01 = float(plane[uint(y0) * w + uint(x1)]);
  const float v10 = float(plane[uint(y1) * w + uint(x0)]);
  const float v11 = float(plane[uint(y1) * w + uint(x1)]);
  return mix(mix(v00, v01, wx), mix(v10, v11, wx), wy);
}

static inline float resize_sample(device const half* plane, uint in_h, uint in_w,
                                  uint out_h, uint out_w, uint oy, uint ox) {
  const float fy = (float(oy) + 0.5f) * (float(in_h) / float(out_h)) - 0.5f;
  const float fx = (float(ox) + 0.5f) * (float(in_w) / float(out_w)) - 0.5f;
  return sample_clamped(plane, in_h, in_w, fy, fx);
}

static inline float read_d2s_z(device const half* y, uint yh, uint yw, ulong y_area, uint c, uint zy, uint zx) {
  const uint sub = ((zy & 1u) << 1u) | (zx & 1u);
  const uint yc = c * 4u + sub;
  return float(y[ulong(yc) * y_area + ulong(zy >> 1u) * yw + (zx >> 1u)]);
}

// Sample channel c of DepthToSpace(Y) (CRD 2x2) at resolution (2*yh, 2*yw), resized to (out_h, out_w).
static inline float d2s_sample_at(device const half* y, uint yh, uint yw, uint c, float fy, float fx) {
  const uint zh = yh * 2u;
  const uint zw = yw * 2u;
  const float cy = clamp(fy, 0.0f, float(zh - 1u));
  const float cx = clamp(fx, 0.0f, float(zw - 1u));
  const uint y0 = uint(floor(cy));
  const uint x0 = uint(floor(cx));
  const uint y1 = min(y0 + 1u, zh - 1u);
  const uint x1 = min(x0 + 1u, zw - 1u);
  const float wy = cy - float(y0);
  const float wx = cx - float(x0);
  const ulong y_area = ulong(yh) * yw;

  const float v00 = read_d2s_z(y, yh, yw, y_area, c, y0, x0);
  const float v01 = read_d2s_z(y, yh, yw, y_area, c, y0, x1);
  const float v10 = read_d2s_z(y, yh, yw, y_area, c, y1, x0);
  const float v11 = read_d2s_z(y, yh, yw, y_area, c, y1, x1);
  return mix(mix(v00, v01, wx), mix(v10, v11, wx), wy);
}

static inline float d2s_resize_sample(device const half* y, uint yh, uint yw, uint c,
                                      uint out_h, uint out_w, uint oy, uint ox) {
  const float zh = float(yh * 2u);
  const float zw = float(yw * 2u);
  const float fy = (float(oy) + 0.5f) * (zh / float(out_h)) - 0.5f;
  const float fx = (float(ox) + 0.5f) * (zw / float(out_w)) - 0.5f;
  return d2s_sample_at(y, yh, yw, c, fy, fx);
}

static inline float cubic_weight(float t) {
  const float a = -0.75f;
  const float x = abs(t);
  if (x <= 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
  if (x < 2.0f) return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
  return 0.0f;
}

static inline float sample_cubic_clamped(device const half* plane, uint h, uint w, float fy, float fx) {
  const float cy = clamp(fy, 0.0f, float(h - 1u));
  const float cx = clamp(fx, 0.0f, float(w - 1u));
  const int y0 = int(floor(cy));
  const int x0 = int(floor(cx));
  const float wy = cy - float(y0);
  const float wx = cx - float(x0);
  float sum = 0.0f;
  for (int dy = -1; dy <= 2; ++dy) {
    const uint iy = uint(clamp(y0 + dy, 0, int(h - 1u)));
    const float ky = cubic_weight(float(dy) - wy);
    for (int dx = -1; dx <= 2; ++dx) {
      const uint ix = uint(clamp(x0 + dx, 0, int(w - 1u)));
      const float kx = cubic_weight(float(dx) - wx);
      sum = fma(float(plane[ulong(iy) * w + ix]), ky * kx, sum);
    }
  }
  return sum;
}

// --- DistilDRBA Fused Kernels ---

struct DrbaReduceParams {
  uint src_h;
  uint src_w;
  uint dst_h;
  uint dst_w;
  uint src_plane_off;
};

kernel void drba_reduce_rgb_f16(
    device const half* pair [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant DrbaReduceParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.dst_w || gid.y >= p.dst_h || gid.z >= 3u) return;
  const ulong src_area = ulong(p.src_h) * p.src_w;
  const ulong dst_area = ulong(p.dst_h) * p.dst_w;
  const float v = resize_sample(pair + ulong(p.src_plane_off + gid.z) * src_area,
                                p.src_h, p.src_w, p.dst_h, p.dst_w, gid.y, gid.x);
  dst[ulong(gid.z) * dst_area + ulong(gid.y) * p.dst_w + gid.x] = half(v);
}

struct DrbaPrepX0Params {
  uint full_h;
  uint full_w;
  uint enc_h;
  uint enc_w;
  uint out_h;
  uint out_w;
};

// Output X_0: 58 x out_h x out_w (0..8 images, 9..56 encodings, 57 tau=2*u).
kernel void drba_prep_x0_f16(
    device const half* img0 [[buffer(0)]],
    device const half* img1 [[buffer(1)]],
    device const half* img2 [[buffer(2)]],
    device const half* f0 [[buffer(3)]],
    device const half* f1 [[buffer(4)]],
    device const half* f2 [[buffer(5)]],
    device const half* pair01 [[buffer(6)]],
    device half* x0 [[buffer(7)]],
    constant DrbaPrepX0Params& p [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.out_w || gid.y >= p.out_h) return;
  const ulong enc_area = ulong(p.enc_h) * p.enc_w;
  const ulong out_area = ulong(p.out_h) * p.out_w;
  const ulong out_px = ulong(gid.y) * p.out_w + gid.x;

  for (uint c = 0u; c < 3u; ++c) {
    x0[ulong(c) * out_area + out_px] = half(resize_sample(img0 + ulong(c) * enc_area, p.enc_h, p.enc_w, p.out_h, p.out_w, gid.y, gid.x));
    x0[ulong(3u + c) * out_area + out_px] = half(resize_sample(img1 + ulong(c) * enc_area, p.enc_h, p.enc_w, p.out_h, p.out_w, gid.y, gid.x));
    x0[ulong(6u + c) * out_area + out_px] = half(resize_sample(img2 + ulong(c) * enc_area, p.enc_h, p.enc_w, p.out_h, p.out_w, gid.y, gid.x));
  }
  for (uint c = 0u; c < 16u; ++c) {
    x0[ulong(9u + c) * out_area + out_px] = half(resize_sample(f0 + ulong(c) * enc_area, p.enc_h, p.enc_w, p.out_h, p.out_w, gid.y, gid.x));
    x0[ulong(25u + c) * out_area + out_px] = half(resize_sample(f1 + ulong(c) * enc_area, p.enc_h, p.enc_w, p.out_h, p.out_w, gid.y, gid.x));
    x0[ulong(41u + c) * out_area + out_px] = half(resize_sample(f2 + ulong(c) * enc_area, p.enc_h, p.enc_w, p.out_h, p.out_w, gid.y, gid.x));
  }
  const float u = float(pair01[6ul * ulong(p.full_h) * ulong(p.full_w)]);
  x0[57ul * out_area + out_px] = half(2.0f * u);
}

struct DrbaStepGlueParams {
  uint full_h;
  uint full_w;
  uint enc_h;
  uint enc_w;
  uint out_h;
  uint out_w;
  uint y_h;
  uint y_w;
};

// Output X_k (k=1,2): 109 x out_h x out_w.
kernel void drba_step_glue_f16(
    device const half* img0 [[buffer(0)]],
    device const half* img1 [[buffer(1)]],
    device const half* img2 [[buffer(2)]],
    device const half* f0 [[buffer(3)]],
    device const half* f1 [[buffer(4)]],
    device const half* f2 [[buffer(5)]],
    device const half* y_prev [[buffer(6)]],
    device const half* pair01 [[buffer(7)]],
    device half* x_out [[buffer(8)]],
    constant DrbaStepGlueParams& p [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.out_w || gid.y >= p.out_h) return;
  const ulong enc_area = ulong(p.enc_h) * p.enc_w;
  const ulong out_area = ulong(p.out_h) * p.out_w;
  const ulong out_px = ulong(gid.y) * p.out_w + gid.x;

  const float u = float(pair01[6ul * ulong(p.full_h) * ulong(p.full_w)]);
  const bool side_is_0 = (u < 0.5f);
  device const half* img_side = side_is_0 ? img0 : img2;
  device const half* f_side = side_is_0 ? f0 : f2;

  // 0..8: reduced images, 9..56: reduced encodings.
  for (uint c = 0u; c < 3u; ++c) {
    x_out[ulong(c) * out_area + out_px] = half(resize_sample(img0 + ulong(c) * enc_area, p.enc_h, p.enc_w, p.out_h, p.out_w, gid.y, gid.x));
    x_out[ulong(3u + c) * out_area + out_px] = half(resize_sample(img1 + ulong(c) * enc_area, p.enc_h, p.enc_w, p.out_h, p.out_w, gid.y, gid.x));
    x_out[ulong(6u + c) * out_area + out_px] = half(resize_sample(img2 + ulong(c) * enc_area, p.enc_h, p.enc_w, p.out_h, p.out_w, gid.y, gid.x));
  }
  for (uint c = 0u; c < 16u; ++c) {
    x_out[ulong(9u + c) * out_area + out_px] = half(resize_sample(f0 + ulong(c) * enc_area, p.enc_h, p.enc_w, p.out_h, p.out_w, gid.y, gid.x));
    x_out[ulong(25u + c) * out_area + out_px] = half(resize_sample(f1 + ulong(c) * enc_area, p.enc_h, p.enc_w, p.out_h, p.out_w, gid.y, gid.x));
    x_out[ulong(41u + c) * out_area + out_px] = half(resize_sample(f2 + ulong(c) * enc_area, p.enc_h, p.enc_w, p.out_h, p.out_w, gid.y, gid.x));
  }

  // Flow = 2.0 * resize_x2(d2s(y_prev, 0..3)).
  const float fl0 = 2.0f * d2s_resize_sample(y_prev, p.y_h, p.y_w, 0u, p.out_h, p.out_w, gid.y, gid.x);
  const float fl1 = 2.0f * d2s_resize_sample(y_prev, p.y_h, p.y_w, 1u, p.out_h, p.out_w, gid.y, gid.x);
  const float fl2 = 2.0f * d2s_resize_sample(y_prev, p.y_h, p.y_w, 2u, p.out_h, p.out_w, gid.y, gid.x);
  const float fl3 = 2.0f * d2s_resize_sample(y_prev, p.y_h, p.y_w, 3u, p.out_h, p.out_w, gid.y, gid.x);

  const float sy1 = float(gid.y) + fl1;
  const float sx1 = float(gid.x) + fl0;
  const float syS = float(gid.y) + fl3;
  const float sxS = float(gid.x) + fl2;
  const float inv_sy = float(p.enc_h) / float(p.out_h);
  const float inv_sx = float(p.enc_w) / float(p.out_w);
  const float esy1 = (sy1 + 0.5f) * inv_sy - 0.5f;
  const float esx1 = (sx1 + 0.5f) * inv_sx - 0.5f;
  const float esyS = (syS + 0.5f) * inv_sy - 0.5f;
  const float esxS = (sxS + 0.5f) * inv_sx - 0.5f;

  // 57..59 warped img1, 60..62 warped img_side.
  for (uint c = 0u; c < 3u; ++c) {
    x_out[ulong(57u + c) * out_area + out_px] = half(sample_clamped(img1 + ulong(c) * enc_area, p.enc_h, p.enc_w, esy1, esx1));
    x_out[ulong(60u + c) * out_area + out_px] = half(sample_clamped(img_side + ulong(c) * enc_area, p.enc_h, p.enc_w, esyS, esxS));
  }
  // 63..78 warped f1, 79..94 warped f_side.
  for (uint c = 0u; c < 16u; ++c) {
    x_out[ulong(63u + c) * out_area + out_px] = half(sample_clamped(f1 + ulong(c) * enc_area, p.enc_h, p.enc_w, esy1, esx1));
    x_out[ulong(79u + c) * out_area + out_px] = half(sample_clamped(f_side + ulong(c) * enc_area, p.enc_h, p.enc_w, esyS, esxS));
  }
  // 95 tau, 96..104 mask + attr, 105..108 flow.
  x_out[95ul * out_area + out_px] = half(2.0f * u);
  for (uint c = 0u; c < 9u; ++c) {
    x_out[ulong(96u + c) * out_area + out_px] = half(d2s_resize_sample(y_prev, p.y_h, p.y_w, 4u + c, p.out_h, p.out_w, gid.y, gid.x));
  }
  x_out[105ul * out_area + out_px] = half(fl0);
  x_out[106ul * out_area + out_px] = half(fl1);
  x_out[107ul * out_area + out_px] = half(fl2);
  x_out[108ul * out_area + out_px] = half(fl3);
}

struct DrbaFinishParams {
  uint full_h;
  uint full_w;
  uint y_h;
  uint y_w;
  uint motion;
};

kernel void drba_finish_f16(
    device const half* pair01 [[buffer(0)]],
    device const half* pair12 [[buffer(1)]],
    device const half* y_last [[buffer(2)]],
    device half* out0 [[buffer(3)]],
    device half* out1 [[buffer(4)]],
    constant DrbaFinishParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.full_w || gid.y >= p.full_h) return;
  const ulong area = ulong(p.full_h) * p.full_w;
  const ulong px = ulong(gid.y) * p.full_w + gid.x;

  const float fl0 = 4.0f * d2s_resize_sample(y_last, p.y_h, p.y_w, 0u, p.full_h, p.full_w, gid.y, gid.x);
  const float fl1 = 4.0f * d2s_resize_sample(y_last, p.y_h, p.y_w, 1u, p.full_h, p.full_w, gid.y, gid.x);
  const float fl2 = 4.0f * d2s_resize_sample(y_last, p.y_h, p.y_w, 2u, p.full_h, p.full_w, gid.y, gid.x);
  const float fl3 = 4.0f * d2s_resize_sample(y_last, p.y_h, p.y_w, 3u, p.full_h, p.full_w, gid.y, gid.x);
  const float m_logit = d2s_resize_sample(y_last, p.y_h, p.y_w, 4u, p.full_h, p.full_w, gid.y, gid.x);
  const float m = 1.0f / (1.0f + fast::exp2(-m_logit * 1.4426950408889634f));

  if (p.motion != 0u) {
    out0[0ul * area + px] = half(fl0);
    out0[1ul * area + px] = half(fl1);
    out0[2ul * area + px] = half(fl2);
    out0[3ul * area + px] = half(fl3);
    out1[px] = half(m);
    return;
  }

  const float u = float(pair01[6ul * area]);
  const bool side_is_0 = (u < 0.5f);
  device const half* side_pair = side_is_0 ? pair01 : pair12;
  const uint side_off = side_is_0 ? 0u : 3u;
  for (uint c = 0u; c < 3u; ++c) {
    const float mid = sample_clamped(pair01 + ulong(3u + c) * area, p.full_h, p.full_w, float(gid.y) + fl1, float(gid.x) + fl0);
    const float side = sample_clamped(side_pair + ulong(side_off + c) * area, p.full_h, p.full_w, float(gid.y) + fl3, float(gid.x) + fl2);
    out0[ulong(c) * area + px] = half(mix(side, mid, m));
  }
}

// --- RIFE Fused Kernels ---

struct RifePrepX0Params {
  uint full_h;
  uint full_w;
  uint out_h;
  uint out_w;
};

// Output X_0: 15 x out_h x out_w (0..2 imgA, 3..5 imgB, 6..9 encA, 10..13 encB, 14 t).
kernel void rife_prep_x0_f16(
    device const half* input [[buffer(0)]],
    device const half* enc_a [[buffer(1)]],
    device const half* enc_b [[buffer(2)]],
    device half* x0 [[buffer(3)]],
    constant RifePrepX0Params& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.out_w || gid.y >= p.out_h) return;
  const ulong full_area = ulong(p.full_h) * p.full_w;
  const ulong out_area = ulong(p.out_h) * p.out_w;
  const ulong px = ulong(gid.y) * p.out_w + gid.x;

  for (uint c = 0u; c < 6u; ++c) {
    x0[ulong(c) * out_area + px] = half(resize_sample(input + ulong(c) * full_area, p.full_h, p.full_w, p.out_h, p.out_w, gid.y, gid.x));
  }
  for (uint c = 0u; c < 4u; ++c) {
    x0[ulong(6u + c) * out_area + px] = half(resize_sample(enc_a + ulong(c) * full_area, p.full_h, p.full_w, p.out_h, p.out_w, gid.y, gid.x));
    x0[ulong(10u + c) * out_area + px] = half(resize_sample(enc_b + ulong(c) * full_area, p.full_h, p.full_w, p.out_h, p.out_w, gid.y, gid.x));
  }
  x0[14ul * out_area + px] = input[6ul * full_area];
}

struct RifeAccumFlowParams {
  uint full_h;
  uint full_w;
  uint y_h;
  uint y_w;
  float scale;
  uint reset;
};

kernel void rife_accum_flow_f16(
    device const half* y_prev [[buffer(0)]],
    device float* flow_acc [[buffer(1)]],
    constant RifeAccumFlowParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.full_w || gid.y >= p.full_h) return;
  const ulong area = ulong(p.full_h) * p.full_w;
  const ulong px = ulong(gid.y) * p.full_w + gid.x;
  for (uint c = 0u; c < 4u; ++c) {
    const float v = d2s_resize_sample(y_prev, p.y_h, p.y_w, c, p.full_h, p.full_w, gid.y, gid.x) * p.scale;
    const ulong off = ulong(c) * area + px;
    flow_acc[off] = (p.reset != 0u) ? v : (flow_acc[off] + v);
  }
}

struct RifeStepGlueParams {
  uint full_h;
  uint full_w;
  uint out_h;
  uint out_w;
  uint y_h;
  uint y_w;
  float reduce;
};

static inline float sample_flow_bilerp(device const float* fp, uint w, uint iy0, uint ix0,
                                       uint iy1, uint ix1, float wy, float wx) {
  const float v00 = fp[ulong(iy0) * w + ix0];
  const float v01 = fp[ulong(iy0) * w + ix1];
  const float v10 = fp[ulong(iy1) * w + ix0];
  const float v11 = fp[ulong(iy1) * w + ix1];
  return mix(mix(v00, v01, wx), mix(v10, v11, wx), wy);
}

// Output X_k (k>=1): 28 x out_h x out_w.
kernel void rife_step_glue_f16(
    device const half* input [[buffer(0)]],
    device const half* enc_a [[buffer(1)]],
    device const half* enc_b [[buffer(2)]],
    device const half* y_prev [[buffer(3)]],
    device const float* flow_acc [[buffer(4)]],
    device half* x_out [[buffer(5)]],
    constant RifeStepGlueParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.out_w || gid.y >= p.out_h) return;
  const ulong full_area = ulong(p.full_h) * p.full_w;
  const ulong out_area = ulong(p.out_h) * p.out_w;
  const ulong px = ulong(gid.y) * p.out_w + gid.x;

  // Map output pixel to full-res half-pixel coordinate.
  const float fy = clamp((float(gid.y) + 0.5f) * (float(p.full_h) / float(p.out_h)) - 0.5f, 0.0f, float(p.full_h - 1u));
  const float fx = clamp((float(gid.x) + 0.5f) * (float(p.full_w) / float(p.out_w)) - 0.5f, 0.0f, float(p.full_w - 1u));
  const uint iy0 = uint(floor(fy));
  const uint ix0 = uint(floor(fx));
  const uint iy1 = min(iy0 + 1u, p.full_h - 1u);
  const uint ix1 = min(ix0 + 1u, p.full_w - 1u);
  const float wy = fy - float(iy0);
  const float wx = fx - float(ix0);

  const float fl0 = sample_flow_bilerp(flow_acc + 0ul * full_area, p.full_w, iy0, ix0, iy1, ix1, wy, wx);
  const float fl1 = sample_flow_bilerp(flow_acc + 1ul * full_area, p.full_w, iy0, ix0, iy1, ix1, wy, wx);
  const float fl2 = sample_flow_bilerp(flow_acc + 2ul * full_area, p.full_w, iy0, ix0, iy1, ix1, wy, wx);
  const float fl3 = sample_flow_bilerp(flow_acc + 3ul * full_area, p.full_w, iy0, ix0, iy1, ix1, wy, wx);

  const float ay = fy + fl1;
  const float ax = fx + fl0;
  const float by = fy + fl3;
  const float bx = fx + fl2;

  for (uint c = 0u; c < 3u; ++c) {
    x_out[ulong(c) * out_area + px] = half(sample_clamped(input + ulong(c) * full_area, p.full_h, p.full_w, ay, ax));
    x_out[ulong(3u + c) * out_area + px] = half(sample_clamped(input + ulong(3u + c) * full_area, p.full_h, p.full_w, by, bx));
  }
  for (uint c = 0u; c < 4u; ++c) {
    x_out[ulong(6u + c) * out_area + px] = half(sample_clamped(enc_a + ulong(c) * full_area, p.full_h, p.full_w, ay, ax));
    x_out[ulong(10u + c) * out_area + px] = half(sample_clamped(enc_b + ulong(c) * full_area, p.full_h, p.full_w, by, bx));
  }
  x_out[14ul * out_area + px] = input[6ul * full_area];
  for (uint c = 0u; c < 9u; ++c) {
    x_out[ulong(15u + c) * out_area + px] = half(d2s_resize_sample(y_prev, p.y_h, p.y_w, 4u + c, p.out_h, p.out_w, gid.y, gid.x));
  }
  const float inv_d = 1.0f / p.reduce;
  x_out[24ul * out_area + px] = half(fl0 * inv_d);
  x_out[25ul * out_area + px] = half(fl1 * inv_d);
  x_out[26ul * out_area + px] = half(fl2 * inv_d);
  x_out[27ul * out_area + px] = half(fl3 * inv_d);
}

struct RifeFinishParams {
  uint full_h;
  uint full_w;
  uint y_h;
  uint y_w;
  uint motion;
  uint cubic;
};

kernel void rife_finish_f16(
    device const half* input [[buffer(0)]],
    device const half* y_last [[buffer(1)]],
    device const float* flow_acc [[buffer(2)]],
    device half* out0 [[buffer(3)]],
    device half* out1 [[buffer(4)]],
    constant RifeFinishParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.full_w || gid.y >= p.full_h) return;
  const ulong area = ulong(p.full_h) * p.full_w;
  const ulong px = ulong(gid.y) * p.full_w + gid.x;

  const float fl0 = flow_acc[0ul * area + px] + d2s_resize_sample(y_last, p.y_h, p.y_w, 0u, p.full_h, p.full_w, gid.y, gid.x);
  const float fl1 = flow_acc[1ul * area + px] + d2s_resize_sample(y_last, p.y_h, p.y_w, 1u, p.full_h, p.full_w, gid.y, gid.x);
  const float fl2 = flow_acc[2ul * area + px] + d2s_resize_sample(y_last, p.y_h, p.y_w, 2u, p.full_h, p.full_w, gid.y, gid.x);
  const float fl3 = flow_acc[3ul * area + px] + d2s_resize_sample(y_last, p.y_h, p.y_w, 3u, p.full_h, p.full_w, gid.y, gid.x);
  const float m_logit = d2s_resize_sample(y_last, p.y_h, p.y_w, 4u, p.full_h, p.full_w, gid.y, gid.x);
  const float m = 1.0f / (1.0f + fast::exp2(-m_logit * 1.4426950408889634f));

  if (p.motion != 0u) {
    out0[0ul * area + px] = half(fl0);
    out0[1ul * area + px] = half(fl1);
    out0[2ul * area + px] = half(fl2);
    out0[3ul * area + px] = half(fl3);
    out1[px] = half(m);
    return;
  }

  for (uint c = 0u; c < 3u; ++c) {
    float a, b;
    if (p.cubic != 0u) {
      a = sample_cubic_clamped(input + ulong(c) * area, p.full_h, p.full_w, float(gid.y) + fl1, float(gid.x) + fl0);
      b = sample_cubic_clamped(input + ulong(3u + c) * area, p.full_h, p.full_w, float(gid.y) + fl3, float(gid.x) + fl2);
    } else {
      a = sample_clamped(input + ulong(c) * area, p.full_h, p.full_w, float(gid.y) + fl1, float(gid.x) + fl0);
      b = sample_clamped(input + ulong(3u + c) * area, p.full_h, p.full_w, float(gid.y) + fl3, float(gid.x) + fl2);
    }
    out0[ulong(c) * area + px] = half(mix(b, a, m));
  }
}
