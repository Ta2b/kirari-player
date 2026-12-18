// The CUDA warp: what moves images along a flow, written once for all its clients (docs/engines.md). Two
// families of taps, in the sections below: the library's (warp::, fused RIFE, TemporalFix, GMFSS, the generic
// entry point) and those of the final warp's windowed planes (Planes).
//
// Three building blocks, all device functions:
// - the tap (Tap): position x + flow in FP32, clamped to a window, then a bilinear or Catmull-Rom read of an
//     FP16 plane;
// - the flow at any scale: a flow tensor smaller than the image (output of a RIFE block in DepthToSpace, NVOF
//     flow on a grid of 4, camera map), enlarged bilinearly at half pixel at the read points only; or an
//     affine motion (camera) evaluated at the point;
// - per-block gathering: the region of a coarse tensor that a block of threads reads, copied once into shared
//     memory by 16-byte reads, then read there by each thread. This removes the largest share of the cost of
//     RIFE's old glue: each thread there read back the flows of all the previous blocks by scattered 2-byte
//     reads.
//
// The reduction by a factor D (half-pixel Resize 1/D of RIFE's graph) is evaluated at the sampled points: the
// mean of the 2 × 2 full-resolution pixels D x + D/2 − 1 + {0, 1}, never an image reduced first.
//
// Method taken from the public description of libaji (block-level gathering, warp at the sampling points,
// specialization by shape); no line of its code (it has no licence).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// --- Library taps ---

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

// Bilinear read of an FP16 plane of width stride.
__device__ __forceinline__ float bilinear(const __half* plane, const Tap& t, int stride) {
  const __half* r0 = plane + t.y0 * stride;
  const __half* r1 = plane + t.y1 * stride;
  const float a = __half2float(r0[t.x0]);
  const float b = __half2float(r0[t.x1]);
  const float d = __half2float(r1[t.x0]);
  const float e = __half2float(r1[t.x1]);
  return (a * (1.0F - t.wx) + b * t.wx) * (1.0F - t.wy) + (d * (1.0F - t.wx) + e * t.wx) * t.wy;
}

__device__ __forceinline__ void catmull_rom_weights(float t, float (&w)[4]) {
  const float t2 = t * t;
  const float t3 = t2 * t;
  w[0] = -0.5F * t3 + t2 - 0.5F * t;
  w[1] = 1.5F * t3 - 2.5F * t2 + 1.0F;
  w[2] = -1.5F * t3 + 2.0F * t2 + 0.5F * t;
  w[3] = 0.5F * t3 - 0.5F * t2;
}

// The 4 × 4 points of a Catmull-Rom read at tap t, clamped to the window (repeated borders): columns, row
// starts (already multiplied by stride) and weights, computed once for all the planes of the point.
struct Footprint {
  std::size_t cols[4];
  std::size_t rows[4];
  float wx[4];
  float wy[4];
};

__device__ __forceinline__ Footprint footprint(const Tap& t, int stride, const Bounds& b) {
  Footprint f;
  catmull_rom_weights(t.wx, f.wx);
  catmull_rom_weights(t.wy, f.wy);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f.cols[i] = static_cast<std::size_t>(min(max(t.x0 - 1 + i, b.left), b.right - 1));
    f.rows[i] = static_cast<std::size_t>(min(max(t.y0 - 1 + i, b.top), b.bottom - 1)) *
                static_cast<std::size_t>(stride);
  }
  return f;
}

// Catmull-Rom (kernels/spec/warp.h: RifeWarp) over the 4 × 4 points, output clamped to the four central
// points (local anti-ringing).
__device__ __forceinline__ float catmull_rom(const __half* plane, const Footprint& f) {
  float sum = 0.0F;
  float lo = 3.0e38F;
  float hi = -3.0e38F;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float acc = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float v = __half2float(plane[f.rows[j] + f.cols[i]]);
      acc += v * f.wx[i];
      if ((i == 1 || i == 2) && (j == 1 || j == 2)) {
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
      }
    }
    sum += acc * f.wy[j];
  }
  return fminf(fmaxf(sum, lo), hi);
}

// The same read without a kept footprint: the points clamped along the loop, which keeps fewer registers
// alive in the kernels that read one point per plane (the end of RIFE, GMFSS's pull).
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

// The region [lo, hi] (bounds included) of a coarse grid of n points that the full-resolution points [p_lo,
// p_hi] enlarged by a factor 1 / inv_scale read: the same arithmetic as coarse_axis, hence exact.
struct Span {
  int lo, hi;
};

__device__ __forceinline__ Span coarse_span(int p_lo, int p_hi, float inv_scale, int n) {
  return {static_cast<int>(coarse_at(p_lo, inv_scale, n)),
          min(static_cast<int>(coarse_at(p_hi, inv_scale, n)) + 1, n - 1)};
}

// A coarse tensor gathered into shared memory: a region of rows × cols pixels, each pixel carrying stride
// halves (channels first .. first + stride − 1 of the source, in order).
struct Staged {
  const __half* data;
  int row0, col0, cols, stride;
  __device__ __forceinline__ const __half* at(int row, int col) const {
    return data + ((row - row0) * cols + (col - col0)) * stride;
  }
};

// Gathers into dst the region [rows] × [cols] of channels first .. first + count − 1 of an FP16 tensor of
// height × width pixels, stored in planes (pitch 0) or per pixel (pitch channels, multiple of 8); dst keeps
// stride channels per pixel (multiple of 8, at least count). Per pixel, 16-byte reads: first a multiple of 8,
// src aligned on 16 bytes, and first + 8 ⌈count / 8⌉ ≤ pitch (otherwise the last read overflows onto the next
// pixel, or past the tensor). All the threads of the block take part; the caller synchronizes afterwards.
__device__ __forceinline__ void stage_region(__half* dst, int stride, const __half* src, int height,
                                             int width, int pitch, int first, int count, Span rows,
                                             Span cols) {
  const int nr = rows.hi - rows.lo + 1;
  const int nc = cols.hi - cols.lo + 1;
  const int threads = static_cast<int>(blockDim.x * blockDim.y);
  const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
  if (pitch > 0) {
    const int chunks = (count + 7) / 8;
    const int total = nr * nc * chunks;
    for (int i = tid; i < total; i += threads) {
      const int q = i % chunks;
      const int pixel = i / chunks;
      const int r = rows.lo + pixel / nc;
      const int c = cols.lo + pixel % nc;
      const auto* from = reinterpret_cast<const uint4*>(
          src + (static_cast<std::int64_t>(r) * width + c) * pitch + first + 8 * q);
      *reinterpret_cast<uint4*>(dst + pixel * stride + 8 * q) = *from;
    }
    return;
  }
  const std::int64_t plane = static_cast<std::int64_t>(height) * width;
  const int total = nr * nc * count;
  for (int i = tid; i < total; i += threads) {
    const int pixel = i % (nr * nc);
    const int ch = i / (nr * nc);
    const int r = rows.lo + pixel / nc;
    const int c = cols.lo + pixel % nc;
    dst[pixel * stride + ch] = src[(first + ch) * plane + static_cast<std::int64_t>(r) * width + c];
  }
}

// Sum of the 2 × 2 sampling points of a reduction, carried by threads lane, lane ^ 1, lane ^ 2 and lane ^ 3
// of the same warp: each comes out with the sum.
__device__ __forceinline__ float sum_quad(float v) {
  v += __shfl_xor_sync(0xFFFFFFFFU, v, 1);
  v += __shfl_xor_sync(0xFFFFFFFFU, v, 2);
  return v;
}

}  // namespace kirari::gpu::cuda::warp
// --- Windowed planes of the final warp ---
//
// The planar FP16 tensors of the pixel kernels (bilinear_at of ref/warp.cpp), read in coordinates relative to
// a window's corner and clamped to it, through the library's taps: Exact (bilinear) for the motion,
// CatmullRom for the final warp's images.

namespace kirari::gpu::cuda {

// The window fw × fh at corner (ox, oy) of the plane_w × plane_h planes of a 1 × C × plane_h × plane_w
// tensor.
struct Planes {
  const __half* data = nullptr;
  int plane_w = 0;
  int plane_h = 0;
  int ox = 0;
  int oy = 0;
  int fw = 0;
  int fh = 0;

  __device__ warp::Bounds bounds() const { return {0, 0, fw, fh}; }
  __device__ warp::Tap tap(float x, float y) const { return warp::tap_at(0, 0, x, y, bounds()); }
  // The window's corner in plane c.
  __device__ const __half* corner(int c) const {
    return data +
           (static_cast<std::size_t>(c) * static_cast<std::size_t>(plane_h) + static_cast<std::size_t>(oy)) *
               static_cast<std::size_t>(plane_w) +
           static_cast<std::size_t>(ox);
  }
};

struct Exact {
  __device__ static float sample(const Planes& t, int c, float x, float y) {
    return warp::bilinear(t.corner(c), t.tap(x, y), t.plane_w);
  }

  // Channels first to first + N − 1 at the same point: the tap computed once.
  template <int N>
  __device__ static void sample_n(const Planes& t, int first, float x, float y, float (&out)[N]) {
    const warp::Tap tap = t.tap(x, y);
#pragma unroll
    for (int k = 0; k < N; ++k) out[k] = warp::bilinear(t.corner(first + k), tap, t.plane_w);
  }
};

// For the images only (the final warp); always read exactly.
struct CatmullRom {
  __device__ static warp::Footprint footprint(const Planes& t, float x, float y) {
    return warp::footprint(t.tap(x, y), t.plane_w, t.bounds());
  }

  // The planes share the points and the weights. Reading them one by one limits the registers.
  template <int N>
  __device__ static void sample_n(const Planes& t, int first, float x, float y, float (&out)[N]) {
    const warp::Footprint f = footprint(t, x, y);
#pragma unroll 1
    for (int k = 0; k < N; ++k) out[k] = warp::catmull_rom(t.corner(first + k), f);
  }

  __device__ static float sample(const Planes& t, int c, float x, float y) {
    float value[1];
    sample_n(t, c, x, y, value);
    return value[0];
  }
};

}  // namespace kirari::gpu::cuda
