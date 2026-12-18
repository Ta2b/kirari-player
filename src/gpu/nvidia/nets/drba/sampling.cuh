// Roundings and sampling shared by the two exact paths of DistilDRBA.
#pragma once

#include <cstddef>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace kirari::gpu::cuda::drba_sample {

__device__ __forceinline__ float rounded(float v) {
  return __half2float(__float2half_rn(v));
}

// The graph's chosen side: true if tau < 1 (image 0), false otherwise (image 2). tau = 2 × plane 6 of pair01;
// the graph's Clip, ((1 - tau) × 4096) clamped to [0, 1], is 0 or 1 for an FP16 tau (tau = 1 is never sent).
__device__ __forceinline__ bool before_side(float tau) {
  return fminf(fmaxf((1.0F - tau) * 4096.0F, 0.0F), 1.0F) >= 0.5F;
}

// 52-channel output of a block; Z = DepthToSpace(CRD, 2)(Y) of zh × zw.
struct SourceZ {
  const __half* y;
  int zh, zw;
  int pitch = 0;
};

// DepthToSpace read on the fly: Z[c][zy][zx] = Y[4c + 2 (zy & 1) + (zx & 1)][zy >> 1][zx >> 1].
__device__ __forceinline__ float read_z(const SourceZ& z, int c, int zy, int zx) {
  const auto channel = static_cast<std::size_t>(4 * c + 2 * (zy & 1) + (zx & 1));
  if (z.pitch != 0) {
    const auto pixel = static_cast<std::size_t>(zy >> 1) * (z.zw / 2) + (zx >> 1);
    return __half2float(z.y[pixel * z.pitch + channel]);
  }
  return __half2float(z.y[(channel * static_cast<std::size_t>(z.zh / 2) + static_cast<std::size_t>(zy >> 1)) *
                              static_cast<std::size_t>(z.zw / 2) +
                          static_cast<std::size_t>(zx >> 1)]);
}

template <int Width, int Height>
struct TileZ {
  const float* values;
  int zh, zw, left, top;
};

template <int Width, int Height>
__device__ __forceinline__ float read_z(const TileZ<Width, Height>& z, int c, int zy, int zx) {
  return z.values[(c * Height + zy - z.top) * Width + zx - z.left];
}

// Half-pixel bilinear Resize by a factor s of Z (channels c0 .. c0 + N - 1) at pixel (px, py) of the enlarged
// plane, rounded to FP16 like the output of the Cast that follows the graph's FP32 Resize.
template <int N, class Z>
__device__ __forceinline__ void enlarge(const Z& z, int c0, int s, int px, int py, float (&r)[N]) {
  const float inv = 1.0F / static_cast<float>(s);
  float sy = (static_cast<float>(py) + 0.5F) * inv - 0.5F;
  float sx = (static_cast<float>(px) + 0.5F) * inv - 0.5F;
  sy = fminf(fmaxf(sy, 0.0F), static_cast<float>(z.zh - 1));
  sx = fminf(fmaxf(sx, 0.0F), static_cast<float>(z.zw - 1));
  const int y0 = static_cast<int>(sy);
  const int x0 = static_cast<int>(sx);
  const int y1 = min(y0 + 1, z.zh - 1);
  const int x1 = min(x0 + 1, z.zw - 1);
  const float wy = sy - static_cast<float>(y0);
  const float wx = sx - static_cast<float>(x0);
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const float a = read_z(z, c0 + i, y0, x0);
    const float b = read_z(z, c0 + i, y0, x1);
    const float c = read_z(z, c0 + i, y1, x0);
    const float e = read_z(z, c0 + i, y1, x1);
    r[i] = rounded((a * (1.0F - wx) + b * wx) * (1.0F - wy) + (c * (1.0F - wx) + e * wx) * wy);
  }
}

// GridSample (bilinear, repeated borders, aligned corners): indices and weights from the position in pixels.
// The graph's normalized grid, base + flow × step brought back by (g + 1) / 2 × (n - 1), is exactly x + flow.
// The shipped FP16 graph computes it in two FP16 sums, with a step of 0.31 px at 1280 wide and 0.47 px at
// 1920; here in FP32, like the original network. The fused path therefore departs from the FP16 graph on
// purpose as long as that graph is not re-exported with its grid in FP32 (tools/rife/convert_rife_fp16.py).
struct Tap {
  int i00, i01, i10, i11;  // indices in an h × w plane
  float wx, wy;
};

__device__ __forceinline__ Tap tap_of(int x, int y, float flow_x, float flow_y, int w, int h) {
  float ix = __fadd_rn(static_cast<float>(x), flow_x);
  float iy = __fadd_rn(static_cast<float>(y), flow_y);
  ix = fminf(fmaxf(ix, 0.0F), static_cast<float>(w - 1));
  iy = fminf(fmaxf(iy, 0.0F), static_cast<float>(h - 1));
  const int x0 = static_cast<int>(ix);
  const int y0 = static_cast<int>(iy);
  const int x1 = min(x0 + 1, w - 1);
  const int y1 = min(y0 + 1, h - 1);
  Tap t;
  t.i00 = y0 * w + x0;
  t.i01 = y0 * w + x1;
  t.i10 = y1 * w + x0;
  t.i11 = y1 * w + x1;
  t.wx = ix - static_cast<float>(x0);
  t.wy = iy - static_cast<float>(y0);
  return t;
}

__device__ __forceinline__ float sample(const __half* plane, const Tap& t) {
  const float a = __half2float(plane[t.i00]);
  const float b = __half2float(plane[t.i01]);
  const float d = __half2float(plane[t.i10]);
  const float e = __half2float(plane[t.i11]);
  return (a * (1.0F - t.wx) + b * t.wx) * (1.0F - t.wy) + (d * (1.0F - t.wx) + e * t.wx) * t.wy;
}

}  // namespace kirari::gpu::cuda::drba_sample
