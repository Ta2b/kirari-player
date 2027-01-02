// Chain I/O, resampling, RIFE framing, optical-flow warp/blend, and ring-slot read/write kernels
// for the native Metal 3/4 Apple Silicon backend.
#include <metal_stdlib>
using namespace metal;

struct IngestParams {
  uint src_w;
  uint src_h;
  uint dst_w;
  uint dst_h;
  uint y_stride_elems;
  uint c_stride_elems;
  uint matrix;  // 0=BT.601, 1=BT.709, 2=BT.2020 NCL
  uint range;   // 0=limited, 1=full
  uint is_10bit;
  uint is_planar;
};

static inline float3 yuv_to_rgb_vec(float y, float u, float v, uint matrix, uint range) {
  if (range == 0u) {
    y = (y - (16.0f / 255.0f)) * (255.0f / 219.0f);
    u = (u - (128.0f / 255.0f)) * (255.0f / 224.0f);
    v = (v - (128.0f / 255.0f)) * (255.0f / 224.0f);
  } else {
    u -= 0.5f;
    v -= 0.5f;
  }
  float kr = 0.2126f;
  float kb = 0.0722f;
  if (matrix == 0u) {
    kr = 0.299f;
    kb = 0.114f;
  } else if (matrix == 2u) {
    kr = 0.2627f;
    kb = 0.0593f;
  }
  const float kg = 1.0f - kr - kb;
  const float r = y + 2.0f * (1.0f - kr) * v;
  const float b = y + 2.0f * (1.0f - kb) * u;
  const float g = y - (2.0f * kr * (1.0f - kr) / kg) * v - (2.0f * kb * (1.0f - kb) / kg) * u;
  return clamp(float3(r, g, b), 0.0f, 1.0f);
}

static inline float load_luma_px(device const uchar* y_u8, device const ushort* y_u16,
                                 constant IngestParams& p, uint x, uint y) {
  const ulong off = ulong(y) * p.y_stride_elems + x;
  if (p.is_10bit != 0u) {
    const float y_inv = p.is_planar != 0u ? (1.0f / 1023.0f) : (1.0f / 65472.0f);
    return float(y_u16[off]) * y_inv;
  }
  return float(y_u8[off]) * (1.0f / 255.0f);
}

static inline float2 load_chroma_px(device const uchar* u_u8, device const uchar* v_u8,
                                    device const ushort* u_u16, device const ushort* v_u16,
                                    constant IngestParams& p, uint cx, uint cy) {
  if (p.is_10bit != 0u) {
    if (p.is_planar != 0u) {
      const float inv = 1.0f / 1023.0f;
      const ulong off = ulong(cy) * p.c_stride_elems + cx;
      return float2(float(u_u16[off]) * inv, float(v_u16[off]) * inv);
    }
    const float inv = 1.0f / 65472.0f;  // P010 stores 10-bit code in top bits (0xFFC0)
    const ulong off = ulong(cy) * p.c_stride_elems + cx * 2u;
    return float2(float(u_u16[off]) * inv, float(u_u16[off + 1u]) * inv);
  }
  const float inv = 1.0f / 255.0f;
  if (p.is_planar != 0u) {
    const ulong off = ulong(cy) * p.c_stride_elems + cx;
    return float2(float(u_u8[off]) * inv, float(v_u8[off]) * inv);
  }
  const ulong off = ulong(cy) * p.c_stride_elems + cx * 2u;
  return float2(float(u_u8[off]) * inv, float(u_u8[off + 1u]) * inv);
}

static inline float sample_luma_bilin(device const uchar* y_u8, device const ushort* y_u16,
                                      constant IngestParams& p, float sx, float sy) {
  sx = clamp(sx, 0.0f, float(p.src_w - 1u));
  sy = clamp(sy, 0.0f, float(p.src_h - 1u));
  const uint x0 = uint(floor(sx));
  const uint y0 = uint(floor(sy));
  const uint x1 = min(x0 + 1u, p.src_w - 1u);
  const uint y1 = min(y0 + 1u, p.src_h - 1u);
  const float fx = sx - float(x0);
  const float fy = sy - float(y0);
  const float t = mix(load_luma_px(y_u8, y_u16, p, x0, y0), load_luma_px(y_u8, y_u16, p, x1, y0), fx);
  const float b = mix(load_luma_px(y_u8, y_u16, p, x0, y1), load_luma_px(y_u8, y_u16, p, x1, y1), fx);
  return mix(t, b, fy);
}

static inline float2 sample_chroma_bilin(device const uchar* u_u8, device const uchar* v_u8,
                                         device const ushort* u_u16, device const ushort* v_u16,
                                         constant IngestParams& p, float sx, float sy) {
  const uint cw = max(1u, p.src_w >> 1u);
  const uint ch = max(1u, p.src_h >> 1u);
  const float cx = clamp((sx - 0.5f) * 0.5f, 0.0f, float(cw - 1u));
  const float cy = clamp((sy - 0.5f) * 0.5f, 0.0f, float(ch - 1u));
  const uint x0 = uint(floor(cx));
  const uint y0 = uint(floor(cy));
  const uint x1 = min(x0 + 1u, cw - 1u);
  const uint y1 = min(y0 + 1u, ch - 1u);
  const float fx = cx - float(x0);
  const float fy = cy - float(y0);
  const float2 c00 = load_chroma_px(u_u8, v_u8, u_u16, v_u16, p, x0, y0);
  const float2 c10 = load_chroma_px(u_u8, v_u8, u_u16, v_u16, p, x1, y0);
  const float2 c01 = load_chroma_px(u_u8, v_u8, u_u16, v_u16, p, x0, y1);
  const float2 c11 = load_chroma_px(u_u8, v_u8, u_u16, v_u16, p, x1, y1);
  return mix(mix(c00, c10, fx), mix(c01, c11, fx), fy);
}

kernel void ingest_yuv_to_rgb_f16(
    device const uchar* y_u8 [[buffer(0)]],
    device const uchar* u_u8 [[buffer(1)]],
    device const uchar* v_u8 [[buffer(2)]],
    device const ushort* y_u16 [[buffer(3)]],
    device const ushort* u_u16 [[buffer(4)]],
    device const ushort* v_u16 [[buffer(5)]],
    device half* dst_rgb [[buffer(6)]],
    constant IngestParams& p [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.dst_w || gid.y >= p.dst_h) return;
  const float scale_x = float(p.src_w) / float(p.dst_w);
  const float scale_y = float(p.src_h) / float(p.dst_h);
  const float sx = (float(gid.x) + 0.5f) * scale_x - 0.5f;
  const float sy = (float(gid.y) + 0.5f) * scale_y - 0.5f;

  float y_val;
  float2 uv_val;
  if (p.dst_w < p.src_w || p.dst_h < p.src_h) {
    // Box-area averaging over the source footprint to avoid aliasing on sharp lineart.
    const float x_lo = max(0.0f, float(gid.x) * scale_x);
    const float x_hi = min(float(p.src_w), float(gid.x + 1u) * scale_x);
    const float y_lo = max(0.0f, float(gid.y) * scale_y);
    const float y_hi = min(float(p.src_h), float(gid.y + 1u) * scale_y);
    const uint ix0 = uint(floor(x_lo));
    const uint ix1 = min(p.src_w - 1u, uint(max(int(ceil(x_hi)) - 1, 0)));
    const uint iy0 = uint(floor(y_lo));
    const uint iy1 = min(p.src_h - 1u, uint(max(int(ceil(y_hi)) - 1, 0)));
    float y_sum = 0.0f;
    float w_sum = 0.0f;
    for (uint iy = iy0; iy <= iy1; ++iy) {
      const float wy = max(0.0f, min(y_hi, float(iy + 1u)) - max(y_lo, float(iy)));
      for (uint ix = ix0; ix <= ix1; ++ix) {
        const float wx = max(0.0f, min(x_hi, float(ix + 1u)) - max(x_lo, float(ix)));
        const float w = wx * wy;
        y_sum = fma(load_luma_px(y_u8, y_u16, p, ix, iy), w, y_sum);
        w_sum += w;
      }
    }
    y_val = w_sum > 0.0f ? (y_sum / w_sum) : sample_luma_bilin(y_u8, y_u16, p, sx, sy);
    uv_val = sample_chroma_bilin(u_u8, v_u8, u_u16, v_u16, p, sx, sy);
  } else {
    y_val = sample_luma_bilin(y_u8, y_u16, p, sx, sy);
    uv_val = sample_chroma_bilin(u_u8, v_u8, u_u16, v_u16, p, sx, sy);
  }

  const float3 rgb = yuv_to_rgb_vec(y_val, uv_val.x, uv_val.y, p.matrix, p.range);
  const ulong plane = ulong(p.dst_h) * p.dst_w;
  const ulong off = ulong(gid.y) * p.dst_w + gid.x;
  dst_rgb[off] = half(rgb.x);
  dst_rgb[plane + off] = half(rgb.y);
  dst_rgb[2ul * plane + off] = half(rgb.z);
}

struct IngestTexParams {
  uint src_w;
  uint src_h;
  uint dst_w;
  uint dst_h;
  uint matrix;    // 0=BT.601, 1=BT.709, 2=BT.2020 NCL
  uint range;     // 0=limited, 1=full
  uint is_10bit;  // P010 stores 10-bit code in top bits (0xFFC0 = 65472)
};

// Zero-copy VideoToolbox CVPixelBuffer (IOSurface -> MTLTexture) ingest to planar FP16 RGB.
kernel void ingest_yuv_tex_to_rgb_f16(
    texture2d<float, access::sample> y_tex [[texture(0)]],
    texture2d<float, access::sample> uv_tex [[texture(1)]],
    device half* dst_rgb [[buffer(0)]],
    constant IngestTexParams& p [[buffer(1)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.dst_w || gid.y >= p.dst_h) return;
  constexpr sampler lin_s(coord::normalized, filter::linear, address::clamp_to_edge);
  const float norm_scale = p.is_10bit != 0u ? (65535.0f / 65472.0f) : 1.0f;
  const float scale_x = float(p.src_w) / float(p.dst_w);
  const float scale_y = float(p.src_h) / float(p.dst_h);
  const float sx = (float(gid.x) + 0.5f) * scale_x;
  const float sy = (float(gid.y) + 0.5f) * scale_y;
  const float2 uv_coord = float2(sx / float(p.src_w), sy / float(p.src_h));

  float y_val;
  if (p.dst_w < p.src_w || p.dst_h < p.src_h) {
    const float x_lo = max(0.0f, float(gid.x) * scale_x);
    const float x_hi = min(float(p.src_w), float(gid.x + 1u) * scale_x);
    const float y_lo = max(0.0f, float(gid.y) * scale_y);
    const float y_hi = min(float(p.src_h), float(gid.y + 1u) * scale_y);
    const uint ix0 = uint(floor(x_lo));
    const uint ix1 = min(p.src_w - 1u, uint(max(int(ceil(x_hi)) - 1, 0)));
    const uint iy0 = uint(floor(y_lo));
    const uint iy1 = min(p.src_h - 1u, uint(max(int(ceil(y_hi)) - 1, 0)));
    float y_sum = 0.0f;
    float w_sum = 0.0f;
    for (uint iy = iy0; iy <= iy1; ++iy) {
      const float wy = max(0.0f, min(y_hi, float(iy + 1u)) - max(y_lo, float(iy)));
      for (uint ix = ix0; ix <= ix1; ++ix) {
        const float wx = max(0.0f, min(x_hi, float(ix + 1u)) - max(x_lo, float(ix)));
        const float w = wx * wy;
        y_sum = fma(y_tex.read(uint2(ix, iy)).r, w, y_sum);
        w_sum += w;
      }
    }
    y_val = (w_sum > 0.0f ? (y_sum / w_sum) : y_tex.sample(lin_s, uv_coord).r) * norm_scale;
  } else {
    y_val = y_tex.sample(lin_s, uv_coord).r * norm_scale;
  }
  const float2 uv_val = uv_tex.sample(lin_s, uv_coord).rg * norm_scale;
  const float3 rgb = yuv_to_rgb_vec(y_val, uv_val.x, uv_val.y, p.matrix, p.range);
  const ulong plane = ulong(p.dst_h) * p.dst_w;
  const ulong off = ulong(gid.y) * p.dst_w + gid.x;
  dst_rgb[off] = half(rgb.x);
  dst_rgb[plane + off] = half(rgb.y);
  dst_rgb[2ul * plane + off] = half(rgb.z);
}

struct ResampleParams {
  uint in_w;
  uint in_h;
  uint out_w;
  uint out_h;
  uint channels;
  uint filter;  // 0=Bilinear, 1=Area, 2=Spline36
};

static inline float spline36_weight(float x) {
  x = abs(x);
  if (x < 1.0f) return ((13.0f / 11.0f * x - 453.0f / 209.0f) * x - 3.0f / 209.0f) * x + 1.0f;
  if (x < 2.0f) {
    x -= 1.0f;
    return ((-6.0f / 11.0f * x + 270.0f / 209.0f) * x - 156.0f / 209.0f) * x;
  }
  if (x < 3.0f) {
    x -= 2.0f;
    return ((1.0f / 11.0f * x - 45.0f / 209.0f) * x + 26.0f / 209.0f) * x;
  }
  return 0.0f;
}

kernel void resample_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant ResampleParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.out_w || gid.y >= p.out_h || gid.z >= p.channels) return;
  const ulong s_plane = ulong(gid.z) * p.in_h * p.in_w;
  const float scale_x = float(p.in_w) / float(p.out_w);
  const float scale_y = float(p.in_h) / float(p.out_h);
  float res = 0.0f;
  if (p.filter == 1u) {
    // Exact box-area mean over the output pixel's footprint.
    const float x_lo = max(0.0f, float(gid.x) * scale_x);
    const float x_hi = min(float(p.in_w), float(gid.x + 1u) * scale_x);
    const float y_lo = max(0.0f, float(gid.y) * scale_y);
    const float y_hi = min(float(p.in_h), float(gid.y + 1u) * scale_y);
    const uint ix0 = uint(floor(x_lo));
    const uint ix1 = min(p.in_w - 1u, uint(max(int(ceil(x_hi)) - 1, 0)));
    const uint iy0 = uint(floor(y_lo));
    const uint iy1 = min(p.in_h - 1u, uint(max(int(ceil(y_hi)) - 1, 0)));
    float sum = 0.0f;
    float w_sum = 0.0f;
    for (uint iy = iy0; iy <= iy1; ++iy) {
      const float wy = max(0.0f, min(y_hi, float(iy + 1u)) - max(y_lo, float(iy)));
      for (uint ix = ix0; ix <= ix1; ++ix) {
        const float wx = max(0.0f, min(x_hi, float(ix + 1u)) - max(x_lo, float(ix)));
        const float w = wx * wy;
        sum = fma(float(src[s_plane + iy * p.in_w + ix]), w, sum);
        w_sum += w;
      }
    }
    res = w_sum > 0.0f ? (sum / w_sum) : 0.0f;
  } else if (p.filter == 2u) {
    // 6x6 separable Spline36 kernel matching kernels/spec/resample.h.
    const float fx = (float(gid.x) + 0.5f) * scale_x - 0.5f;
    const float fy = (float(gid.y) + 0.5f) * scale_y - 0.5f;
    const int x0 = int(floor(fx));
    const int y0 = int(floor(fy));
    float w_sum = 0.0f;
    float acc = 0.0f;
    for (int dy = -2; dy <= 3; ++dy) {
      const uint sy = uint(clamp(y0 + dy, 0, int(p.in_h) - 1));
      const float wy = spline36_weight(fy - float(y0 + dy));
      float row = 0.0f;
      float rw = 0.0f;
      for (int dx = -2; dx <= 3; ++dx) {
        const uint sx = uint(clamp(x0 + dx, 0, int(p.in_w) - 1));
        const float wx = spline36_weight(fx - float(x0 + dx));
        row = fma(float(src[s_plane + sy * p.in_w + sx]), wx, row);
        rw += wx;
      }
      acc = fma(row, wy, acc);
      w_sum += rw * wy;
    }
    res = w_sum != 0.0f ? (acc / w_sum) : 0.0f;
  } else {
    const float fx = clamp((float(gid.x) + 0.5f) * scale_x - 0.5f, 0.0f, float(p.in_w - 1u));
    const float fy = clamp((float(gid.y) + 0.5f) * scale_y - 0.5f, 0.0f, float(p.in_h - 1u));
    const uint x0 = uint(floor(fx));
    const uint y0 = uint(floor(fy));
    const uint x1 = min(x0 + 1u, p.in_w - 1u);
    const uint y1 = min(y0 + 1u, p.in_h - 1u);
    const float wx = fx - float(x0);
    const float wy = fy - float(y0);
    const float v00 = float(src[s_plane + y0 * p.in_w + x0]);
    const float v01 = float(src[s_plane + y0 * p.in_w + x1]);
    const float v10 = float(src[s_plane + y1 * p.in_w + x0]);
    const float v11 = float(src[s_plane + y1 * p.in_w + x1]);
    res = mix(mix(v00, v01, wx), mix(v10, v11, wx), wy);
  }
  dst[(ulong(gid.z) * p.out_h + gid.y) * p.out_w + gid.x] = half(res);
}

struct RifeInputParams {
  uint img_w;
  uint img_h;
  uint pad_w;
  uint pad_h;
  uint left;
  uint top;
  uint planes;     // 7 or 11
  uint mode;       // 0=full, 1=pair (skip grid), 2=time only
  float t;
};

kernel void rife_input_f16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant RifeInputParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.pad_w || gid.y >= p.pad_h) return;
  const ulong plane = ulong(p.pad_h) * p.pad_w;
  const ulong off = ulong(gid.y) * p.pad_w + gid.x;

  dst[6ul * plane + off] = half(p.t);
  if (p.mode == 2u) return;

  const bool inside = gid.x >= p.left && gid.x < p.left + p.img_w &&
                      gid.y >= p.top && gid.y < p.top + p.img_h;
  if (inside) {
    const ulong src_plane = ulong(p.img_h) * p.img_w;
    const ulong src_off = ulong(gid.y - p.top) * p.img_w + (gid.x - p.left);
    for (uint c = 0u; c < 3u; ++c) {
      dst[ulong(c) * plane + off] = a[ulong(c) * src_plane + src_off];
      dst[ulong(c + 3u) * plane + off] = b[ulong(c) * src_plane + src_off];
    }
  } else {
    for (uint c = 0u; c < 3u; ++c) {
      dst[ulong(c) * plane + off] = half(0.0h);
      dst[ulong(c + 3u) * plane + off] = half(0.0h);
    }
  }

  if (p.mode == 0u && p.planes == 11u) {
    const float sx = p.pad_w > 1u ? (2.0f / float(p.pad_w - 1u)) : 0.0f;
    const float sy = p.pad_h > 1u ? (2.0f / float(p.pad_h - 1u)) : 0.0f;
    dst[7ul * plane + off] = half(float(gid.x) * sx - 1.0f);
    dst[8ul * plane + off] = half(float(gid.y) * sy - 1.0f);
    dst[9ul * plane + off] = half(sx);
    dst[10ul * plane + off] = half(sy);
  }
}

struct RifeCropParams {
  uint img_w;
  uint img_h;
  uint pad_w;
  uint pad_h;
  uint left;
  uint top;
};

kernel void rife_crop_f16(
    device const half* src [[buffer(0)]],
    device half* dst [[buffer(1)]],
    constant RifeCropParams& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.img_w || gid.y >= p.img_h || gid.z >= 3u) return;
  const ulong s_off = (ulong(gid.z) * p.pad_h + (gid.y + p.top)) * p.pad_w + (gid.x + p.left);
  const ulong d_off = (ulong(gid.z) * p.img_h + gid.y) * p.img_w + gid.x;
  dst[d_off] = src[s_off];
}

struct WarpBlendParams {
  uint w;
  uint h;
  uint fw;
  uint fh;
  int win_x;
  int win_y;
  int win_w;
  int win_h;
  float t;
  uint at_instant;
  uint catmull_rom;
};

static inline float sample_plane_bilin(device const half* p, uint w, uint h, float x, float y) {
  x = clamp(x, 0.0f, float(w - 1u));
  y = clamp(y, 0.0f, float(h - 1u));
  const uint x0 = uint(floor(x));
  const uint y0 = uint(floor(y));
  const uint x1 = min(x0 + 1u, w - 1u);
  const uint y1 = min(y0 + 1u, h - 1u);
  const float fx = x - float(x0);
  const float fy = y - float(y0);
  const float top = mix(float(p[y0 * w + x0]), float(p[y0 * w + x1]), fx);
  const float bot = mix(float(p[y1 * w + x0]), float(p[y1 * w + x1]), fx);
  return mix(top, bot, fy);
}

static inline float sample_plane_catmull(device const half* p, uint w, uint h, float x, float y) {
  x = clamp(x, 0.0f, float(w - 1u));
  y = clamp(y, 0.0f, float(h - 1u));
  const int x0 = int(floor(x));
  const int y0 = int(floor(y));
  const float fx = x - float(x0);
  const float fy = y - float(y0);
  const float fx2 = fx * fx;
  const float fx3 = fx2 * fx;
  const float fy2 = fy * fy;
  const float fy3 = fy2 * fy;
  const float wx[4] = {-0.5f * fx3 + fx2 - 0.5f * fx, 1.5f * fx3 - 2.5f * fx2 + 1.0f,
                       -1.5f * fx3 + 2.0f * fx2 + 0.5f * fx, 0.5f * fx3 - 0.5f * fx2};
  const float wy[4] = {-0.5f * fy3 + fy2 - 0.5f * fy, 1.5f * fy3 - 2.5f * fy2 + 1.0f,
                       -1.5f * fy3 + 2.0f * fy2 + 0.5f * fy, 0.5f * fy3 - 0.5f * fy2};
  float sum = 0.0f;
  float mn = INFINITY;
  float mx = -INFINITY;
  for (int dy = -1; dy <= 2; ++dy) {
    const uint sy = uint(clamp(y0 + dy, 0, int(h) - 1));
    float row = 0.0f;
    for (int dx = -1; dx <= 2; ++dx) {
      const uint sx = uint(clamp(x0 + dx, 0, int(w) - 1));
      const float v = float(p[sy * w + sx]);
      if (dy >= 0 && dy <= 1 && dx >= 0 && dx <= 1) {
        mn = min(mn, v);
        mx = max(mx, v);
      }
      row = fma(v, wx[dx + 1], row);
    }
    sum = fma(row, wy[dy + 1], sum);
  }
  return clamp(sum, mn, mx);
}

static inline float sample_plane_win_bilin(device const half* p, uint w, uint h,
                                           int win_x, int win_y, int win_w, int win_h,
                                           float u, float v) {
  (void)h;
  const float x = clamp(u, 0.0f, float(max(win_w - 1, 0))) + float(win_x);
  const float y = clamp(v, 0.0f, float(max(win_h - 1, 0))) + float(win_y);
  const uint x0 = uint(floor(x));
  const uint y0 = uint(floor(y));
  const uint x1 = min(x0 + 1u, uint(win_x + win_w - 1));
  const uint y1 = min(y0 + 1u, uint(win_y + win_h - 1));
  const float fx = x - float(x0);
  const float fy = y - float(y0);
  const float top = mix(float(p[y0 * w + x0]), float(p[y0 * w + x1]), fx);
  const float bot = mix(float(p[y1 * w + x0]), float(p[y1 * w + x1]), fx);
  return mix(top, bot, fy);
}

kernel void warp_blend_f16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device const half* flow [[buffer(2)]],
    device const half* mask [[buffer(3)]],
    device half* dst [[buffer(4)]],
    constant WarpBlendParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.w || gid.y >= p.h) return;
  const float sx = float(p.w) / float(p.win_w);
  const float sy = float(p.h) / float(p.win_h);
  const float u = (float(gid.x) + 0.5f) / sx - 0.5f;
  const float v = (float(gid.y) + 0.5f) / sy - 0.5f;
  const ulong f_plane = ulong(p.fh) * p.fw;

  float f0x = sample_plane_win_bilin(flow, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u, v);
  float f0y = sample_plane_win_bilin(flow + f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u, v);
  float f1x = sample_plane_win_bilin(flow + 2ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u, v);
  float f1y = sample_plane_win_bilin(flow + 3ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u, v);
  float m = clamp(sample_plane_win_bilin(mask, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u, v), 0.0f, 1.0f);

  if (p.at_instant == 0u && abs(p.t - 0.5f) > 1e-4f) {
    const float u2 = u - ((1.0f - p.t) * f0x + p.t * f1x);
    const float v2 = v - ((1.0f - p.t) * f0y + p.t * f1y);
    const float dx = sample_plane_win_bilin(flow + 2ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2) -
                     sample_plane_win_bilin(flow, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2);
    const float dy = sample_plane_win_bilin(flow + 3ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2) -
                     sample_plane_win_bilin(flow + f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2);
    f0x = -p.t * dx;
    f0y = -p.t * dy;
    f1x = (1.0f - p.t) * dx;
    f1y = (1.0f - p.t) * dy;
    const float mm = clamp(sample_plane_win_bilin(mask, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2),
                           1e-4f, 1.0f - 1e-4f);
    const float logit = log(mm / (1.0f - mm)) + 2.591f * log((1.0f - p.t) / p.t);
    m = 1.0f / (1.0f + fast::exp2(-logit * 1.4426950408889634f));
  }

  const float ax = float(gid.x) + sx * f0x;
  const float ay = float(gid.y) + sy * f0y;
  const float bx = float(gid.x) + sx * f1x;
  const float by = float(gid.y) + sy * f1y;
  const ulong img_plane = ulong(p.h) * p.w;
  const ulong off = ulong(gid.y) * p.w + gid.x;
  for (uint c = 0u; c < 3u; ++c) {
    const device half* ap = a + ulong(c) * img_plane;
    const device half* bp = b + ulong(c) * img_plane;
    const float av = p.catmull_rom != 0u ? sample_plane_catmull(ap, p.w, p.h, ax, ay)
                                         : sample_plane_bilin(ap, p.w, p.h, ax, ay);
    const float bv = p.catmull_rom != 0u ? sample_plane_catmull(bp, p.w, p.h, bx, by)
                                         : sample_plane_bilin(bp, p.w, p.h, bx, by);
    dst[ulong(c) * img_plane + off] = half(mix(bv, av, m));
  }
}

struct WarpBlendPosesParams {
  uint w;
  uint h;
  uint fw;
  uint fh;
  int win_x;
  int win_y;
  int win_w;
  int win_h;
  float t;
  uint has_prev;
  uint catmull_rom;
};

// DRBA-style pose-keeping backward warp and blend (matches kernels/spec/poses.h).
kernel void warp_blend_poses_f16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device const half* flow [[buffer(2)]],
    device const half* mask [[buffer(3)]],
    device const half* prev_flow [[buffer(4)]],
    device half* dst [[buffer(5)]],
    constant WarpBlendPosesParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.w || gid.y >= p.h) return;
  const float sx = float(p.w) / float(p.win_w);
  const float sy = float(p.h) / float(p.win_h);
  const float u = (float(gid.x) + 0.5f) / sx - 0.5f;
  const float v = (float(gid.y) + 0.5f) / sy - 0.5f;
  const ulong f_plane = ulong(p.fh) * p.fw;

  const float f0x_u = sample_plane_win_bilin(flow, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u, v);
  const float f0y_u = sample_plane_win_bilin(flow + f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u, v);
  const float f1x_u = sample_plane_win_bilin(flow + 2ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u, v);
  const float f1y_u = sample_plane_win_bilin(flow + 3ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u, v);

  float tp = p.t;
  for (int k = 0; k < 2; ++k) {
    const float u2 = u - ((1.0f - tp) * f0x_u + tp * f1x_u);
    const float v2 = v - ((1.0f - tp) * f0y_u + tp * f1y_u);
    const float dx = sample_plane_win_bilin(flow + 2ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2) -
                     sample_plane_win_bilin(flow, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2);
    const float dy = sample_plane_win_bilin(flow + 3ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2) -
                     sample_plane_win_bilin(flow + f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2);
    float before = 0.0f;
    if (p.has_prev != 0u) {
      const float pax = u - tp * dx;
      const float pay = v - tp * dy;
      float qx = pax;
      float qy = pay;
      for (int step = 0; step < 2; ++step) {
        const float nx = pax - sample_plane_win_bilin(prev_flow + 2ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, qx, qy);
        const float ny = pay - sample_plane_win_bilin(prev_flow + 3ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, qx, qy);
        qx = nx;
        qy = ny;
      }
      const float pdx = sample_plane_win_bilin(prev_flow + 2ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, qx, qy) -
                        sample_plane_win_bilin(prev_flow, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, qx, qy);
      const float pdy = sample_plane_win_bilin(prev_flow + 3ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, qx, qy) -
                        sample_plane_win_bilin(prev_flow + f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, qx, qy);
      before = length(float2(pdx, pdy));
    }
    const float now = length(float2(dx, dy));
    const float r = (before + 0.01f) / (before + now + 0.02f);
    const float pt = p.t < 0.5f ? (2.0f * p.t * r) : (1.0f - 2.0f * (1.0f - p.t) * r);
    tp = clamp(pt, 1e-3f, 1.0f - 1e-3f);
  }

  const float u2 = u - ((1.0f - tp) * f0x_u + tp * f1x_u);
  const float v2 = v - ((1.0f - tp) * f0y_u + tp * f1y_u);
  const float tx = sample_plane_win_bilin(flow + 2ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2) -
                   sample_plane_win_bilin(flow, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2);
  const float ty = sample_plane_win_bilin(flow + 3ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2) -
                   sample_plane_win_bilin(flow + f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2);
  const float mm = clamp(sample_plane_win_bilin(mask, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2),
                         1e-4f, 1.0f - 1e-4f);
  const float logit = log(mm / (1.0f - mm)) + 2.591f * log((1.0f - tp) / tp);
  const float m = 1.0f / (1.0f + fast::exp2(-logit * 1.4426950408889634f));

  const float ax = float(gid.x) + sx * (-tp * tx);
  const float ay = float(gid.y) + sy * (-tp * ty);
  const float bx = float(gid.x) + sx * ((1.0f - tp) * tx);
  const float by = float(gid.y) + sy * ((1.0f - tp) * ty);
  const ulong img_plane = ulong(p.h) * p.w;
  const ulong off = ulong(gid.y) * p.w + gid.x;
  for (uint c = 0u; c < 3u; ++c) {
    const device half* ap = a + ulong(c) * img_plane;
    const device half* bp = b + ulong(c) * img_plane;
    const float av = p.catmull_rom != 0u ? sample_plane_catmull(ap, p.w, p.h, ax, ay)
                                         : sample_plane_bilin(ap, p.w, p.h, ax, ay);
    const float bv = p.catmull_rom != 0u ? sample_plane_catmull(bp, p.w, p.h, bx, by)
                                         : sample_plane_bilin(bp, p.w, p.h, bx, by);
    dst[ulong(c) * img_plane + off] = half(mix(bv, av, m));
  }
}

struct RingParams {
  uint w;
  uint h;
  uint stride_pixels;
};

kernel void write_ring_rgba16(
    device const half* src_rgb [[buffer(0)]],
    device ushort4* dst_rgba [[buffer(1)]],
    constant RingParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.w || gid.y >= p.h) return;
  const ulong plane = ulong(p.h) * p.w;
  const ulong off = ulong(gid.y) * p.w + gid.x;
  const ushort r = ushort(clamp(rint(clamp(float(src_rgb[off]), 0.0f, 1.0f) * 65535.0f), 0.0f, 65535.0f));
  const ushort g = ushort(clamp(rint(clamp(float(src_rgb[plane + off]), 0.0f, 1.0f) * 65535.0f), 0.0f, 65535.0f));
  const ushort b = ushort(clamp(rint(clamp(float(src_rgb[2ul * plane + off]), 0.0f, 1.0f) * 65535.0f), 0.0f, 65535.0f));
  dst_rgba[ulong(gid.y) * p.stride_pixels + gid.x] = ushort4(r, g, b, 65535);
}

kernel void read_ring_rgba16(
    device const ushort4* src_rgba [[buffer(0)]],
    device half* dst_rgb [[buffer(1)]],
    constant RingParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.w || gid.y >= p.h) return;
  const ushort4 px = src_rgba[ulong(gid.y) * p.stride_pixels + gid.x];
  const float inv = 1.0f / 65535.0f;
  const ulong plane = ulong(p.h) * p.w;
  const ulong off = ulong(gid.y) * p.w + gid.x;
  dst_rgb[off] = half(float(px.x) * inv);
  dst_rgb[plane + off] = half(float(px.y) * inv);
  dst_rgb[2ul * plane + off] = half(float(px.z) * inv);
}

kernel void gmfss_frames_f16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant RifeCropParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.pad_w || gid.y >= p.pad_h) return;
  const uint sx = uint(clamp(int(gid.x) - int(p.left), 0, int(p.img_w) - 1));
  const uint sy = uint(clamp(int(gid.y) - int(p.top), 0, int(p.img_h) - 1));
  const ulong s_plane = ulong(p.img_h) * p.img_w;
  const ulong d_plane = ulong(p.pad_h) * p.pad_w;
  const ulong s_off = ulong(sy) * p.img_w + sx;
  const ulong d_off = ulong(gid.y) * p.pad_w + gid.x;
  for (uint c = 0u; c < 3u; ++c) {
    dst[ulong(c) * d_plane + d_off] = a[ulong(c) * s_plane + s_off];
    dst[ulong(c + 3u) * d_plane + d_off] = b[ulong(c) * s_plane + s_off];
  }
}

struct SoftSplatParams {
  uint c;
  uint h;
  uint w;
  float s;
};

kernel void soft_splat_f16(
    device const half* src [[buffer(0)]],
    device const half* motion [[buffer(1)]],
    device atomic_int* num [[buffer(2)]],
    device atomic_uint* den [[buffer(3)]],
    constant SoftSplatParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.w || gid.y >= p.h) return;
  const ulong plane = ulong(p.h) * p.w;
  const ulong off = ulong(gid.y) * p.w + gid.x;
  const float fx = float(motion[off]) * p.s;
  const float fy = float(motion[plane + off]) * p.s;
  const float z = clamp(float(motion[2ul * plane + off]), -10.0f, 10.0f);
  const float weight = fast::exp2(z * 1.4426950408889634f);
  const float tx = float(gid.x) + fx;
  const float ty = float(gid.y) + fy;
  const int x0 = int(floor(tx));
  const int y0 = int(floor(ty));
  const float wx = tx - float(x0);
  const float wy = ty - float(y0);
  for (int dy = 0; dy < 2; ++dy) {
    const int iy = y0 + dy;
    if (iy < 0 || uint(iy) >= p.h) continue;
    const float ry = dy == 0 ? (1.0f - wy) : wy;
    for (int dx = 0; dx < 2; ++dx) {
      const int ix = x0 + dx;
      if (ix < 0 || uint(ix) >= p.w) continue;
      const float rx = dx == 0 ? (1.0f - wx) : wx;
      const float wq = rx * ry * weight;
      const ulong dst_idx = ulong(iy) * p.w + uint(ix);
      atomic_fetch_add_explicit(den + dst_idx, uint(clamp(rint(wq * 4096.0f), 0.0f, 1.0e8f)),
                                memory_order_relaxed);
      for (uint c = 0u; c < p.c; ++c) {
        const float val = float(src[ulong(c) * plane + off]) * wq;
        atomic_fetch_add_explicit(num + ulong(c) * plane + dst_idx,
                                  int(clamp(rint(val * 4096.0f), -1.0e8f, 1.0e8f)), memory_order_relaxed);
      }
    }
  }
}

kernel void soft_splat_resolve_f16(
    device const int* num [[buffer(0)]],
    device const uint* den [[buffer(1)]],
    device half* dst [[buffer(2)]],
    constant SoftSplatParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.w || gid.y >= p.h || gid.z >= p.c) return;
  const ulong plane = ulong(p.h) * p.w;
  const ulong idx = ulong(gid.y) * p.w + gid.x;
  const uint d = den[idx];
  dst[ulong(gid.z) * plane + idx] = d > 0u ? half(float(num[ulong(gid.z) * plane + idx]) / float(d)) : half(0.0h);
}

struct PairDiffParams {
  uint w;
  uint h;
  uint blocks_x;
  float kr;
  float kb;
  float levels;
};

kernel void rgb_pair_diff_f16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device float* block_sums [[buffer(2)]],
    device uint* block_scores [[buffer(3)]],
    device atomic_uint* worst_block [[buffer(4)]],
    constant PairDiffParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tid2 [[thread_position_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_sums[8];
  if (tid < 8u) tg_sums[tid] = 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint x = tgid.x * 16u + tid2.x;
  const uint y = tgid.y * 16u + tid2.y;
  float diff = 0.0f;
  if (x < p.w && y < p.h) {
    const ulong plane = ulong(p.h) * p.w;
    const ulong off = ulong(y) * p.w + x;
    const float kg = 1.0f - p.kr - p.kb;
    const float ya = p.kr * float(a[off]) + kg * float(a[plane + off]) + p.kb * float(a[2ul * plane + off]);
    const float yb = p.kr * float(b[off]) + kg * float(b[plane + off]) + p.kb * float(b[2ul * plane + off]);
    diff = fabs(ya - yb);
  }
  const float s_sum = simd_sum(diff);
  if (simd_lane == 0u && simd_id < 8u) tg_sums[simd_id] = s_sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    float total = 0.0f;
    for (uint i = 0u; i < 8u; ++i) total += tg_sums[i];
    const uint bw = min(16u, p.w - tgid.x * 16u);
    const uint bh = min(16u, p.h - tgid.y * 16u);
    const uint n = max(1u, bw * bh);
    const uint blk = tgid.y * p.blocks_x + tgid.x;
    block_sums[blk] = total;
    const uint score = uint((total / float(n)) * p.levels * 256.0f);
    block_scores[blk] = score;
    atomic_fetch_max_explicit(worst_block, score, memory_order_relaxed);
  }
}

struct FlowMaxParams {
  uint plane_width;
  uint plane_height;
  uint area_x;
  uint area_y;
  uint area_width;
  uint area_height;
};

kernel void flow_max_f16(
    device const half* flow [[buffer(0)]],
    device atomic_uint* result [[buffer(1)]],
    constant FlowMaxParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint group_bins[256];
  atomic_store_explicit(&group_bins[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (gid.x < p.area_width && gid.y < p.area_height) {
    float m = 0.0f;
    const ulong plane = ulong(p.plane_width) * p.plane_height;
    const ulong i = ulong(p.area_y + gid.y) * p.plane_width + (p.area_x + gid.x);
    for (uint c = 0u; c < 4u; ++c) {
      const float v = fabs(float(flow[ulong(c) * plane + i]));
      m = v > m ? v : m;  // NaN never wins
    }
    const float scaled = m * 4.0f;  // 1 / kFlowBinStep (0.25)
    const uint bin = scaled >= 255.0f ? 255u : uint(scaled);
    atomic_fetch_add_explicit(&group_bins[bin], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint count = atomic_load_explicit(&group_bins[tid], memory_order_relaxed);
  if (count != 0u) atomic_fetch_add_explicit(result + tid, count, memory_order_relaxed);
}

struct FillConstParams {
  uint count;
  float value;
};

kernel void fill_constant_f16(
    device half* dst [[buffer(0)]],
    constant FillConstParams& p [[buffer(1)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid < p.count) dst[tid] = half(p.value);
}

static inline ushort to_u16_unorm(float v) {
  return ushort(clamp(rint(clamp(v, 0.0f, 1.0f) * 65535.0f), 0.0f, 65535.0f));
}

// Fused warp + blend + RGBA16 UNORM ring write (eliminates intermediate RGB F16 frame).
kernel void warp_blend_ring_rgba16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device const half* flow [[buffer(2)]],
    device const half* mask [[buffer(3)]],
    device ushort4* dst_rgba [[buffer(4)]],
    constant WarpBlendParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.w || gid.y >= p.h) return;
  const float sx = float(p.w) / float(p.win_w);
  const float sy = float(p.h) / float(p.win_h);
  const float u = (float(gid.x) + 0.5f) / sx - 0.5f;
  const float v = (float(gid.y) + 0.5f) / sy - 0.5f;
  const ulong f_plane = ulong(p.fh) * p.fw;

  float f0x = sample_plane_win_bilin(flow, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u, v);
  float f0y = sample_plane_win_bilin(flow + f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u, v);
  float f1x = sample_plane_win_bilin(flow + 2ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u, v);
  float f1y = sample_plane_win_bilin(flow + 3ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u, v);
  float m = clamp(sample_plane_win_bilin(mask, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u, v), 0.0f, 1.0f);

  if (p.at_instant == 0u && abs(p.t - 0.5f) > 1e-4f) {
    const float u2 = u - ((1.0f - p.t) * f0x + p.t * f1x);
    const float v2 = v - ((1.0f - p.t) * f0y + p.t * f1y);
    const float dx = sample_plane_win_bilin(flow + 2ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2) -
                     sample_plane_win_bilin(flow, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2);
    const float dy = sample_plane_win_bilin(flow + 3ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2) -
                     sample_plane_win_bilin(flow + f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2);
    f0x = -p.t * dx;
    f0y = -p.t * dy;
    f1x = (1.0f - p.t) * dx;
    f1y = (1.0f - p.t) * dy;
    const float mm = clamp(sample_plane_win_bilin(mask, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2),
                           1e-4f, 1.0f - 1e-4f);
    const float logit = log(mm / (1.0f - mm)) + 2.591f * log((1.0f - p.t) / p.t);
    m = 1.0f / (1.0f + fast::exp2(-logit * 1.4426950408889634f));
  }

  const float ax = float(gid.x) + sx * f0x;
  const float ay = float(gid.y) + sy * f0y;
  const float bx = float(gid.x) + sx * f1x;
  const float by = float(gid.y) + sy * f1y;
  const ulong img_plane = ulong(p.h) * p.w;
  float rgb[3];
  for (uint c = 0u; c < 3u; ++c) {
    const device half* ap = a + ulong(c) * img_plane;
    const device half* bp = b + ulong(c) * img_plane;
    const float av = p.catmull_rom != 0u ? sample_plane_catmull(ap, p.w, p.h, ax, ay)
                                         : sample_plane_bilin(ap, p.w, p.h, ax, ay);
    const float bv = p.catmull_rom != 0u ? sample_plane_catmull(bp, p.w, p.h, bx, by)
                                         : sample_plane_bilin(bp, p.w, p.h, bx, by);
    rgb[c] = mix(bv, av, m);
  }
  dst_rgba[ulong(gid.y) * p.w + gid.x] = ushort4(to_u16_unorm(rgb[0]), to_u16_unorm(rgb[1]), to_u16_unorm(rgb[2]), 65535);
}

// Fused DRBA pose-keeping warp + blend + RGBA16 UNORM ring write.
kernel void warp_blend_poses_ring_rgba16(
    device const half* a [[buffer(0)]],
    device const half* b [[buffer(1)]],
    device const half* flow [[buffer(2)]],
    device const half* mask [[buffer(3)]],
    device const half* prev_flow [[buffer(4)]],
    device ushort4* dst_rgba [[buffer(5)]],
    constant WarpBlendPosesParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.w || gid.y >= p.h) return;
  const float sx = float(p.w) / float(p.win_w);
  const float sy = float(p.h) / float(p.win_h);
  const float u = (float(gid.x) + 0.5f) / sx - 0.5f;
  const float v = (float(gid.y) + 0.5f) / sy - 0.5f;
  const ulong f_plane = ulong(p.fh) * p.fw;

  const float f0x_u = sample_plane_win_bilin(flow, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u, v);
  const float f0y_u = sample_plane_win_bilin(flow + f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u, v);
  const float f1x_u = sample_plane_win_bilin(flow + 2ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u, v);
  const float f1y_u = sample_plane_win_bilin(flow + 3ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u, v);

  float tp = p.t;
  for (int k = 0; k < 2; ++k) {
    const float u2 = u - ((1.0f - tp) * f0x_u + tp * f1x_u);
    const float v2 = v - ((1.0f - tp) * f0y_u + tp * f1y_u);
    const float dx = sample_plane_win_bilin(flow + 2ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2) -
                     sample_plane_win_bilin(flow, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2);
    const float dy = sample_plane_win_bilin(flow + 3ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2) -
                     sample_plane_win_bilin(flow + f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2);
    float before = 0.0f;
    if (p.has_prev != 0u) {
      const float pax = u - tp * dx;
      const float pay = v - tp * dy;
      float qx = pax;
      float qy = pay;
      for (int step = 0; step < 2; ++step) {
        const float nx = pax - sample_plane_win_bilin(prev_flow + 2ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, qx, qy);
        const float ny = pay - sample_plane_win_bilin(prev_flow + 3ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, qx, qy);
        qx = nx;
        qy = ny;
      }
      const float pdx = sample_plane_win_bilin(prev_flow + 2ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, qx, qy) -
                        sample_plane_win_bilin(prev_flow, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, qx, qy);
      const float pdy = sample_plane_win_bilin(prev_flow + 3ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, qx, qy) -
                        sample_plane_win_bilin(prev_flow + f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, qx, qy);
      before = length(float2(pdx, pdy));
    }
    const float now = length(float2(dx, dy));
    const float r = (before + 0.01f) / (before + now + 0.02f);
    const float pt = p.t < 0.5f ? (2.0f * p.t * r) : (1.0f - 2.0f * (1.0f - p.t) * r);
    tp = clamp(pt, 1e-3f, 1.0f - 1e-3f);
  }

  const float u2 = u - ((1.0f - tp) * f0x_u + tp * f1x_u);
  const float v2 = v - ((1.0f - tp) * f0y_u + tp * f1y_u);
  const float tx = sample_plane_win_bilin(flow + 2ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2) -
                   sample_plane_win_bilin(flow, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2);
  const float ty = sample_plane_win_bilin(flow + 3ul * f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2) -
                   sample_plane_win_bilin(flow + f_plane, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2);
  const float mm = clamp(sample_plane_win_bilin(mask, p.fw, p.fh, p.win_x, p.win_y, p.win_w, p.win_h, u2, v2),
                         1e-4f, 1.0f - 1e-4f);
  const float logit = log(mm / (1.0f - mm)) + 2.591f * log((1.0f - tp) / tp);
  const float m = 1.0f / (1.0f + fast::exp2(-logit * 1.4426950408889634f));

  const float ax = float(gid.x) + sx * (-tp * tx);
  const float ay = float(gid.y) + sy * (-tp * ty);
  const float bx = float(gid.x) + sx * ((1.0f - tp) * tx);
  const float by = float(gid.y) + sy * ((1.0f - tp) * ty);
  const ulong img_plane = ulong(p.h) * p.w;
  float rgb[3];
  for (uint c = 0u; c < 3u; ++c) {
    const device half* ap = a + ulong(c) * img_plane;
    const device half* bp = b + ulong(c) * img_plane;
    const float av = p.catmull_rom != 0u ? sample_plane_catmull(ap, p.w, p.h, ax, ay)
                                         : sample_plane_bilin(ap, p.w, p.h, ax, ay);
    const float bv = p.catmull_rom != 0u ? sample_plane_catmull(bp, p.w, p.h, bx, by)
                                         : sample_plane_bilin(bp, p.w, p.h, bx, by);
    rgb[c] = mix(bv, av, m);
  }
  dst_rgba[ulong(gid.y) * p.w + gid.x] = ushort4(to_u16_unorm(rgb[0]), to_u16_unorm(rgb[1]), to_u16_unorm(rgb[2]), 65535);
}

struct FrameStatsSampleParams {
  uint w;
  uint h;
  uint grid_w;
  uint grid_h;
};

// Samples the exact kGridW x kGridH analysis points into a tiny planar FP32 buffer for async readback.
kernel void frame_stats_sample_f16(
    device const half* src [[buffer(0)]],
    device float* dst_rgb [[buffer(1)]],
    constant FrameStatsSampleParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= p.grid_w || gid.y >= p.grid_h) return;
  const uint sx = min(((2u * gid.x + 1u) * p.w) / (2u * p.grid_w), p.w - 1u);
  const uint sy = min(((2u * gid.y + 1u) * p.h) / (2u * p.grid_h), p.h - 1u);
  const ulong s_plane = ulong(p.h) * p.w;
  const ulong d_plane = ulong(p.grid_h) * p.grid_w;
  const ulong s_off = ulong(sy) * p.w + sx;
  const ulong d_off = ulong(gid.y) * p.grid_w + gid.x;
  dst_rgb[d_off] = float(src[s_off]);
  dst_rgb[d_plane + d_off] = float(src[s_plane + s_off]);
  dst_rgb[2ul * d_plane + d_off] = float(src[2ul * s_plane + s_off]);
}
