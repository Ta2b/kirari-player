// The images of the final warp, read at a point: three FP16 planes of width × height, clamped to the frame.
//
// Catmull-Rom reads four rows of four halves per plane. Inside the frame, two aligned words of 8 bytes cover
// a row wherever it starts; shifting the four weights of the row onto their eight halves, once for the
// twelve rows, replaces the alignment of the data of each row. A row is summed in FP16, two halves at a time;
// the four rows in FP32.
#pragma once

#include <cstddef>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/kernels/warp/warp.cuh"

namespace kirari::gpu::cuda::warp {

struct Image {
  int width, height;
  float right, bottom;  // the last column, the last row
  // The first of the 4 × 4 points may lie in inner_width × inner_height for their two words to stay in the
  // frame; none may when the rows of the two images do not start on 8 bytes.
  unsigned inner_width, inner_height;
};

// The position along an axis whose last point is last, clamped: the point before it, the fraction.
struct Place {
  int at;
  float part;
};

__device__ __forceinline__ Place place(float p, float last) {
  p = fminf(fmaxf(p, 0.0F), last);
  const int at = static_cast<int>(p);
  return {at, p - static_cast<float>(at)};
}

// --- Catmull-Rom by words ---

struct WordTap {
  unsigned x, y;      // the first of the 4 × 4 points
  bool late;          // the row starts in the second half of its first word
  unsigned shift;     // brings the two central points of the row to the bottom of a word
  __half2 across[4];  // the weights on the eight halves of the two words, by pairs
  float down[4];
};

__device__ __forceinline__ __half2 half2_of(unsigned bits) {
  return *reinterpret_cast<const __half2*>(&bits);
}

__device__ __forceinline__ unsigned bits_of(__half2 v) {
  return *reinterpret_cast<const unsigned*>(&v);
}

__device__ __forceinline__ WordTap word_tap(const Place& px, const Place& py) {
  WordTap w;
  w.x = static_cast<unsigned>(px.at - 1);
  w.y = static_cast<unsigned>(py.at - 1);
  float row[4];
  catmull_rom_weights(px.part, row);
  catmull_rom_weights(py.part, w.down);
  const unsigned first = bits_of(__floats2half2_rn(row[0], row[1]));
  const unsigned second = bits_of(__floats2half2_rn(row[2], row[3]));
  const unsigned odd = (w.x & 1U) * 16U;
  const unsigned p0 = first << odd;
  const unsigned p1 = __funnelshift_l(first, second, odd);
  const unsigned p2 = __funnelshift_l(second, 0U, odd);
  w.late = (w.x & 2U) != 0U;
  w.shift = 16U + odd;
  w.across[0] = half2_of(w.late ? 0U : p0);
  w.across[1] = half2_of(w.late ? p0 : p1);
  w.across[2] = half2_of(w.late ? p1 : p2);
  w.across[3] = half2_of(w.late ? p2 : 0U);
  return w;
}

// The least and the greatest of the four halves of two pairs.
__device__ __forceinline__ float2 extremes(__half2 a, __half2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  float2 r;
  asm("{ .reg .f16x2 m; .reg .f16 l, h; min.f16x2 m, %1, %2; mov.b32 {l, h}, m; min.f16 l, l, h; cvt.f32.f16 "
      "%0, l; }"
      : "=f"(r.x)
      : "r"(bits_of(a)), "r"(bits_of(b)));
  asm("{ .reg .f16x2 m; .reg .f16 l, h; max.f16x2 m, %1, %2; mov.b32 {l, h}, m; max.f16 l, l, h; cvt.f32.f16 "
      "%0, l; }"
      : "=f"(r.y)
      : "r"(bits_of(a)), "r"(bits_of(b)));
  return r;
#else  // Turing has no minimum of halves
  const float2 x = __half22float2(a);
  const float2 y = __half22float2(b);
  return make_float2(fminf(fminf(x.x, x.y), fminf(y.x, y.y)), fmaxf(fmaxf(x.x, x.y), fmaxf(y.x, y.y)));
#endif
}

// One plane at the tap, clamped to its four central points (local anti-ringing, as catmull_rom).
__device__ __forceinline__ float catmull_rom_words(const __half* plane, const WordTap& t, unsigned stride) {
  float sum = 0.0F;
  __half2 middle[2];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const auto* row = reinterpret_cast<const uint2*>(plane + ((t.y + j) * stride + (t.x & ~3U)));
    const uint2 l = __ldg(row);
    const uint2 h = __ldg(row + 1);
    __half2 r = __hmul2(half2_of(l.x), t.across[0]);
    r = __hfma2(half2_of(l.y), t.across[1], r);
    r = __hfma2(half2_of(h.x), t.across[2], r);
    r = __hfma2(half2_of(h.y), t.across[3], r);
    const float2 pair = __half22float2(r);
    sum += (pair.x + pair.y) * t.down[j];
    if (j == 1 || j == 2)
      middle[j - 1] = half2_of(__funnelshift_rc(t.late ? l.y : l.x, t.late ? h.x : l.y, t.shift));
  }
  const float2 limits = extremes(middle[0], middle[1]);
  return fminf(fmaxf(sum, limits.x), limits.y);
}

// --- The three planes ---

// Near the border, each of the 4 × 4 points is clamped to the frame. A row per turn, whose weight is rotated
// out of the four: few registers beside the path of nearly all the pixels.
__device__ __forceinline__ float3 cubic_clamped(const Image& image, const __half* data, std::size_t plane,
                                                const Place& px, const Place& py) {
  float across[4];
  float down[4];
  catmull_rom_weights(px.part, across);
  catmull_rom_weights(py.part, down);
  const int column[4] = {max(px.at - 1, 0), px.at, min(px.at + 1, image.width - 1),
                         min(px.at + 2, image.width - 1)};
  float sum[3] = {0.0F, 0.0F, 0.0F};
  float lo[3] = {3.0e38F, 3.0e38F, 3.0e38F};
  float hi[3] = {-3.0e38F, -3.0e38F, -3.0e38F};
#pragma unroll 1
  for (int j = 0; j < 4; ++j) {
    const __half* row = data + min(max(py.at - 1 + j, 0), image.height - 1) * image.width;
    const float weight = down[0];
    down[0] = down[1];
    down[1] = down[2];
    down[2] = down[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = __half2float(__ldg(row + c * plane + column[i]));
      sum[c] += (v[0] * across[0] + v[1] * across[1] + v[2] * across[2] + v[3] * across[3]) * weight;
      if (j == 1 || j == 2) {
        lo[c] = fminf(lo[c], fminf(v[1], v[2]));
        hi[c] = fmaxf(hi[c], fmaxf(v[1], v[2]));
      }
    }
  }
  return make_float3(fminf(fmaxf(sum[0], lo[0]), hi[0]), fminf(fmaxf(sum[1], lo[1]), hi[1]),
                     fminf(fmaxf(sum[2], lo[2]), hi[2]));
}

// The colour of image data at (x, y). The planes are written out: an output indexed by a loop goes through
// the stack.
template <bool kCubic>
__device__ __forceinline__ float3 image_at(const Image& image, const __half* data, float x, float y) {
  const Place px = place(x, image.right);
  const Place py = place(y, image.bottom);
  const auto stride = static_cast<unsigned>(image.width);
  const std::size_t plane = static_cast<std::size_t>(stride) * static_cast<unsigned>(image.height);
  if constexpr (kCubic) {
    if (static_cast<unsigned>(px.at - 1) >= image.inner_width ||
        static_cast<unsigned>(py.at - 1) >= image.inner_height)
      return cubic_clamped(image, data, plane, px, py);
    const WordTap w = word_tap(px, py);
    return make_float3(catmull_rom_words(data, w, stride), catmull_rom_words(data + plane, w, stride),
                       catmull_rom_words(data + 2 * plane, w, stride));
  } else {
    const Tap t{px.at,  min(px.at + 1, image.width - 1), py.at, min(py.at + 1, image.height - 1), px.part,
                py.part};
    return make_float3(bilinear(data, t, image.width), bilinear(data + plane, t, image.width),
                       bilinear(data + 2 * plane, t, image.width));
  }
}

}  // namespace kirari::gpu::cuda::warp
