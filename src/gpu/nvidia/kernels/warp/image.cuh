// The images of the final warp, read at a point: three FP16 planes of width × height, clamped to the frame.
//
// Catmull-Rom reads four rows of four halves per plane. Inside the frame, two aligned words of 8 bytes cover
// a row wherever it starts; shifting the four weights of the row onto their eight halves, once for the
// twelve rows, replaces the alignment of the data of each row. The points are summed in FP16, two halves at a
// time.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <type_traits>

#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/kernels/warp/warp.cuh"

namespace kirari::gpu::cuda::warp {

struct Image {
  int width, height;
  float right, bottom;  // the last column, the last row
  // Between (1, 1) and there, excluded, the two words of the rows of the 4 × 4 points stay in the frame: no
  // point does when the rows of the two images do not start on 8 bytes.
  float inner_right, inner_bottom;
  unsigned row;  // words of 8 bytes from a row to the next one
};

// The three planes of an image.
struct Planes {
  const __half* colour[3];
};

// The point before a position from 0 to 2^23, and the fraction. The point comes out of the mantissa of a sum
// rounded down: an SM converts few floats to integers at a time.
struct Place {
  int at;
  float part;
};

__device__ __forceinline__ Place place(float p) {
  const float whole = __fadd_rd(p, 8388608.0F);
  return {static_cast<int>(__float_as_uint(whole) - 0x4B000000U), p - (whole - 8388608.0F)};
}

// Along an axis whose last point is last, clamped.
__device__ __forceinline__ Place place(float p, float last) {
  return place(fminf(fmaxf(p, 0.0F), last));
}

// The channels of a point as the sums leave them, until the blend: halves, but on Turing, which compares and
// clamps floats only.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
using Level = float;
#else
using Level = __half;
#endif
__device__ __forceinline__ float float_of(float v) {
  return v;
}
__device__ __forceinline__ float float_of(__half v) {
  return __half2float(v);
}

template <typename T>
struct Colour {
  T r, g, b;
};

// --- Catmull-Rom by words ---

struct WordTap {
  unsigned rows[4];   // the first word of each row, in words of 8 bytes from the start of a plane
  bool late;          // the row starts in the second half of its first word
  unsigned middle;    // where its two central points are, for __byte_perm
  __half2 across[4];  // the weights on the eight halves of the two words, by pairs
  __half2 down[2];    // those of the rows, by pairs
};

__device__ __forceinline__ __half2 half2_of(unsigned bits) {
  return *reinterpret_cast<const __half2*>(&bits);
}

__device__ __forceinline__ unsigned bits_of(__half2 v) {
  return *reinterpret_cast<const unsigned*>(&v);
}

__device__ __forceinline__ WordTap word_tap(const Image& image, const Place& px, const Place& py) {
  WordTap w;
  const auto x = static_cast<unsigned>(px.at - 1);
  const unsigned start = static_cast<unsigned>(py.at - 1) * image.row + (x >> 2U);
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) w.rows[j] = start + j * image.row;
  float row[4];
  float column[4];
  catmull_rom_weights(px.part, row);
  catmull_rom_weights(py.part, column);
  w.down[0] = __floats2half2_rn(column[0], column[1]);
  w.down[1] = __floats2half2_rn(column[2], column[3]);
  // The four halves of the weights, moved by as many halves as the row starts late in its two words.
  const unsigned at = x & 3U;
  const unsigned long long weights =
      static_cast<unsigned long long>(bits_of(__floats2half2_rn(row[2], row[3]))) << 32U |
      bits_of(__floats2half2_rn(row[0], row[1]));
  const unsigned long long low = weights << (16U * at);
  const unsigned long long high = (weights >> 1U) >> (63U - 16U * at);
  w.across[0] = half2_of(static_cast<unsigned>(low));
  w.across[1] = half2_of(static_cast<unsigned>(low >> 32U));
  w.across[2] = half2_of(static_cast<unsigned>(high));
  w.across[3] = half2_of(static_cast<unsigned>(high >> 32U));
  w.late = at >= 2U;
  w.middle = (0x5432U + at * 0x2222U) & 0x7777U;
  return w;
}

// The two halves of a sum added, between the least and the greatest of the four halves of two pairs.
__device__ __forceinline__ Level clamped(__half2 sum, __half2 a, __half2 b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const __half v = __hadd(__low2half(sum), __high2half(sum));
  __half r;
  asm("{ .reg .f16x2 m, n; .reg .f16 a, b, c, d, lo, hi, up; min.f16x2 m, %2, %3; mov.b32 {a, b}, m; "
      "min.f16 lo, a, b; max.f16x2 n, %2, %3; mov.b32 {c, d}, n; max.f16 hi, c, d; max.f16 up, %1, lo; "
      "min.f16 %0, up, hi; }"
      : "=h"(*reinterpret_cast<short*>(&r))
      : "h"(*reinterpret_cast<const short*>(&v)), "r"(bits_of(a)), "r"(bits_of(b)));
  return r;
#else
  const float2 v = __half22float2(sum);
  const float2 x = __half22float2(a);
  const float2 y = __half22float2(b);
  return fminf(fmaxf(v.x + v.y, fminf(fminf(x.x, x.y), fminf(y.x, y.y))),
               fmaxf(fmaxf(x.x, x.y), fmaxf(y.x, y.y)));
#endif
}

// One plane at the tap, clamped to its four central points (local anti-ringing, as catmull_rom). The rows at
// the ends, of small weights, are added first: a sum in FP16 loses less.
__device__ __forceinline__ Level catmull_rom_words(const __half* plane, const WordTap& t) {
  __half2 sum;
  __half2 middle[2];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int j = k < 2 ? 3 * k : k - 1;
    const auto* words = reinterpret_cast<const uint2*>(plane) + t.rows[j];
    const uint2 l = __ldg(words);
    const uint2 h = __ldg(words + 1);
    __half2 row = __hmul2(half2_of(l.x), t.across[0]);
    row = __hfma2(half2_of(l.y), t.across[1], row);
    row = __hfma2(half2_of(h.x), t.across[2], row);
    row = __hfma2(half2_of(h.y), t.across[3], row);
    const __half2 pair = t.down[j / 2];
    const __half2 weight = __half2half2(j % 2 == 0 ? __low2half(pair) : __high2half(pair));
    sum = k == 0 ? __hmul2(row, weight) : __hfma2(row, weight, sum);
    if (k >= 2) middle[k - 2] = half2_of(__byte_perm(t.late ? h.x : l.x, l.y, t.middle));
  }
  return clamped(sum, middle[0], middle[1]);
}

// Whether the 4 × 4 points around (x, y) are read by words.
__device__ __forceinline__ bool inside(const Image& image, float x, float y) {
  return x >= 1.0F && y >= 1.0F && x < image.inner_right && y < image.inner_bottom;
}

__device__ __forceinline__ Colour<Level> cubic_inside(const Image& image, const Planes& from, float x,
                                                      float y) {
  const WordTap w = word_tap(image, place(x), place(y));
  return {catmull_rom_words(from.colour[0], w), catmull_rom_words(from.colour[1], w),
          catmull_rom_words(from.colour[2], w)};
}

// --- Point by point ---

// Near the border, each of the 4 × 4 points is clamped to the frame. A row per turn, whose weight is rotated
// out of the four: few registers beside the path of nearly all the pixels.
__device__ __forceinline__ Colour<Level> cubic_clamped(const Image& image, const Planes& from, float x,
                                                       float y) {
  const Place px = place(x, image.right);
  const Place py = place(y, image.bottom);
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
    const int row = min(max(py.at - 1 + j, 0), image.height - 1) * image.width;
    const float weight = down[0];
    down[0] = down[1];
    down[1] = down[2];
    down[2] = down[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = __half2float(__ldg(from.colour[c] + (row + column[i])));
      sum[c] += (v[0] * across[0] + v[1] * across[1] + v[2] * across[2] + v[3] * across[3]) * weight;
      if (j == 1 || j == 2) {
        lo[c] = fminf(lo[c], fminf(v[1], v[2]));
        hi[c] = fmaxf(hi[c], fmaxf(v[1], v[2]));
      }
    }
  }
  const auto level = [&](int c) { return static_cast<Level>(fminf(fmaxf(sum[c], lo[c]), hi[c])); };
  return {level(0), level(1), level(2)};
}

__device__ __forceinline__ Colour<float> bilinear_at(const Image& image, const Planes& from, float x,
                                                     float y) {
  const Place px = place(x, image.right);
  const Place py = place(y, image.bottom);
  const Tap t{px.at,  min(px.at + 1, image.width - 1), py.at, min(py.at + 1, image.height - 1), px.part,
              py.part};
  return {bilinear(from.colour[0], t, image.width), bilinear(from.colour[1], t, image.width),
          bilinear(from.colour[2], t, image.width)};
}

template <bool kCubic>
using Taken = Colour<std::conditional_t<kCubic, Level, float>>;

// The colours of the two images, a at (at.x, at.y), b at (at.z, at.w).
template <bool kCubic>
__device__ __forceinline__ void colours_at(const Image& image, const Planes (&from)[2], const float4& at,
                                           Taken<kCubic> (&to)[2]) {
  if constexpr (!kCubic) {
    to[0] = bilinear_at(image, from[0], at.x, at.y);
    to[1] = bilinear_at(image, from[1], at.z, at.w);
  } else if (inside(image, at.x, at.y) && inside(image, at.z, at.w)) {
    to[0] = cubic_inside(image, from[0], at.x, at.y);
    to[1] = cubic_inside(image, from[1], at.z, at.w);
  } else {
    to[0] = cubic_clamped(image, from[0], at.x, at.y);
    to[1] = cubic_clamped(image, from[1], at.z, at.w);
  }
}

}  // namespace kirari::gpu::cuda::warp
