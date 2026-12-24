// The CUDA warp: what moves images along a flow, written once for its clients (docs/cuda-kernels.md): RIFE's
// image, GMFSS, and the final warp, whose own reads are in motion.cuh and image.cuh.
//
// - The tap (Tap): position x + flow in FP32, clamped to a window, then a bilinear or Catmull-Rom read of an
//   FP16 plane.
// - The flow at any scale: a tensor smaller than the image, enlarged bilinearly at half pixel at the read
//   points only.
//
// Method taken from the public description of libaji (warp at the sampling points, specialization by shape);
// no line of its code (it has no licence).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace kirari::gpu::cuda::warp {

__device__ __forceinline__ float rounded(float v) {
  return __half2float(__float2half_rn(v));
}

// The readable window of an image: [left, right[ × [top, bottom[.
struct Bounds {
  int left, top, right, bottom;
};

// The four neighbours and the weights of a bilinear read at (x + fx, y + fy), clamped to the window (repeated
// borders). Sum in __fadd_rn: the same rounding as RIFE's FP32 grid.
struct Tap {
  int x0, x1, y0, y1;
  float wx, wy;
};

__device__ __forceinline__ Tap tap_at(int x, int y, float fx, float fy, const Bounds& b) {
  float ix = __fadd_rn(static_cast<float>(x), fx);
  float iy = __fadd_rn(static_cast<float>(y), fy);
  ix = fminf(fmaxf(ix, static_cast<float>(b.left)), static_cast<float>(b.right - 1));
  iy = fminf(fmaxf(iy, static_cast<float>(b.top)), static_cast<float>(b.bottom - 1));
  Tap t;
  t.x0 = static_cast<int>(ix);
  t.y0 = static_cast<int>(iy);
  t.x1 = min(t.x0 + 1, b.right - 1);
  t.y1 = min(t.y0 + 1, b.bottom - 1);
  t.wx = ix - static_cast<float>(t.x0);
  t.wy = iy - static_cast<float>(t.y0);
  return t;
}

// The bilinear blend of four neighbours (a, b on the first row, d, e on the second), in the order every
// bilinear read of the native kernels takes.
__device__ __forceinline__ float blend(float a, float b, float d, float e, float wx, float wy) {
  return (a * (1.0F - wx) + b * wx) * (1.0F - wy) + (d * (1.0F - wx) + e * wx) * wy;
}

// Bilinear read of an FP16 plane of width stride.
__device__ __forceinline__ float bilinear(const __half* plane, const Tap& t, int stride) {
  const __half* r0 = plane + t.y0 * stride;
  const __half* r1 = plane + t.y1 * stride;
  return blend(__half2float(r0[t.x0]), __half2float(r0[t.x1]), __half2float(r1[t.x0]), __half2float(r1[t.x1]),
               t.wx, t.wy);
}

// −t (1 − t)² / 2, (3 t³ − 5 t² + 2) / 2, (−3 t³ + 4 t² + t) / 2 and −t² (1 − t) / 2, in nine operations.
__device__ __forceinline__ void catmull_rom_weights(float t, float (&w)[4]) {
  const float u = 1.0F - t;
  const float a = -0.5F * t * u;
  w[0] = a * u;
  w[3] = a * t;
  w[1] = fmaf(-2.0F, w[0], u + w[3]);
  w[2] = fmaf(-2.0F, w[3], t + w[0]);
}

// Catmull-Rom (kernels/spec/warp.h: RifeWarp) over the 4 × 4 points around tap t, clamped to the window
// (repeated borders), output clamped to the four central points (local anti-ringing). The points are clamped
// along the loop, which keeps fewer registers alive.
__device__ __forceinline__ float catmull_rom(const __half* plane, const Tap& t, int stride, const Bounds& b) {
  float wx[4];
  float wy[4];
  catmull_rom_weights(t.wx, wx);
  catmull_rom_weights(t.wy, wy);
  float sum = 0.0F;
  float lo = 3.0e38F;
  float hi = -3.0e38F;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const __half* row = plane + min(max(t.y0 - 1 + j, b.top), b.bottom - 1) * stride;
    float acc = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float v = __half2float(row[min(max(t.x0 - 1 + i, b.left), b.right - 1)]);
      acc += v * wx[i];
      if ((i == 1 || i == 2) && (j == 1 || j == 2)) {
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
      }
    }
    sum += acc * wy[j];
  }
  return fminf(fmaxf(sum, lo), hi);
}

// Half-pixel bilinear enlargement by a factor s (Resize of the graph): the position in the coarse grid of n
// points of a full-resolution point p, clamped.
__device__ __forceinline__ float coarse_at(int p, float inv_scale, int n) {
  const float s = (static_cast<float>(p) + 0.5F) * inv_scale - 0.5F;
  return fminf(fmaxf(s, 0.0F), static_cast<float>(n - 1));
}

// The two coarse neighbours and the weight along an axis.
struct Axis {
  int i0, i1;
  float w;
};

__device__ __forceinline__ Axis coarse_axis(int p, float inv_scale, int n) {
  const float s = coarse_at(p, inv_scale, n);
  Axis a;
  a.i0 = static_cast<int>(s);
  a.i1 = min(a.i0 + 1, n - 1);
  a.w = s - static_cast<float>(a.i0);
  return a;
}

__device__ __forceinline__ float lerp2(float a, float b, float c, float e, const Axis& x, const Axis& y) {
  return (a * (1.0F - x.w) + b * x.w) * (1.0F - y.w) + (c * (1.0F - x.w) + e * x.w) * y.w;
}

}  // namespace kirari::gpu::cuda::warp
