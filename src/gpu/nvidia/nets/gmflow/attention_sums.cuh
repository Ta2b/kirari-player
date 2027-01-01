// The queries of a warp of the window attention (nets/gmflow/window_attention.cuh), their softmax and its
// sums: Σ p · v and Σ p over the keys met so far, for 32 queries.
//
// The products of the queries by the keys are those of 8-bit numbers, twice as many at a time as in f16;
// each query and each key has its scale, that of the query with log2(e) / √128.
//
// The softmax is done as the keys come: the exponentials are taken in base 2, from an integer reference
// above the largest score of the row so far. The reference rises when a score comes too close to it, and the
// sums are then multiplied by a power of two, which is exact. They are never divided by the sum of the
// exponentials: the norm undoes any scale, its epsilon apart.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/resident.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/nets/gmflow/block.cuh"
#include "gpu/nvidia/nets/gmflow/windows.h"

namespace kirari::gpu::cuda::gmflow {

using resident::as_half2, resident::as_word;

// 2^n for an integer; 0 far below.
__device__ __forceinline__ float power(float n) {
  return __int_as_float(max(static_cast<int>(n) + 127, 0) << 23);
}

// The rows of a lane go by [below 16, then the others][g, then g + 8].
using PerRow = float[2][2];

// 32 rows × 128 channels, as the products leave them.
using Rows = std::uint32_t[2][16][2];

// --- Queries and sums ---

// Those of a tile (nets/gmflow/windows.h).
struct QueryTile {
  std::uint32_t q[2][4][4];  // the A fragments of 32 queries, in 8 bits
  PerRow scale;

  // Tile −1, none: the first one is loaded, and must not be used.
  __device__ __forceinline__ void load(const uint4* tiles, int tile, unsigned lane) {
    const uint4* const from = tiles + static_cast<std::int64_t>(max(tile, 0)) * (kPackedBytes / 16);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint4 v = __ldg(from + i * 32 + lane);
      std::uint32_t (&to)[4] = q[i / 4][i % 4];
      to[0] = v.x;
      to[1] = v.y;
      to[2] = v.z;
      to[3] = v.w;
    }
    const uint4 v = __ldg(from + kPackedScales + lane / 4);
    scale[0][0] = __uint_as_float(v.x);
    scale[0][1] = __uint_as_float(v.y);
    scale[1][0] = __uint_as_float(v.z);
    scale[1][1] = __uint_as_float(v.w);
  }
  // Writes a tile. row_score[m][r]: scale factor per row (m=0: rows <16, m=1: >=16; r=0: g, r=1: g+8).
  __device__ __forceinline__ static void write(uint4* tiles, int tile, const Rows& rows,
                                               const float (&row_score)[2][2]) {
    const unsigned lane = threadIdx.x & 31;
    uint4* const to = tiles + static_cast<std::int64_t>(tile) * (kPackedBytes / 16);
    float scales[4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      __half2 top[2] = {size(rows[m][0][0]), size(rows[m][0][1])};
#pragma unroll
      for (int n = 1; n < 16; ++n)
#pragma unroll
        for (int r = 0; r < 2; ++r) top[r] = __hmax2(top[r], size(rows[m][n][r]));
      __half2 both = __hmax2(low(top[0], top[1]), high(top[0], top[1]));
      both = __hmax2(both, other(both, 1));
      both = __hmax2(both, other(both, 2));
      const __half2 by = to_bytes(both), of_row[2] = {low(by, by), high(by, by)};
      const float2 inverse = __half22float2(by);
      scales[2 * m] = row_score[m][0] * ptx::inverse_fast(inverse.x);
      scales[2 * m + 1] = row_score[m][1] * ptx::inverse_fast(inverse.y);
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const auto four = [&](int half, int r) {
          return bytes(rows[m][4 * c + 2 * half][r], rows[m][4 * c + 2 * half + 1][r], of_row[r]);
        };
        to[(4 * m + c) * 32 + lane] = make_uint4(four(0, 0), four(0, 1), four(1, 0), four(1, 1));
      }
    }
    if (lane % 4 == 0)
      to[kPackedScales + lane / 4] = make_uint4(__float_as_uint(scales[0]), __float_as_uint(scales[1]),
                                                __float_as_uint(scales[2]), __float_as_uint(scales[3]));
  }
  __device__ __forceinline__ static void write(uint4* tiles, int tile, const Rows& rows, float score) {
    const float same[2][2] = {{score, score}, {score, score}};
    write(tiles, tile, rows, same);
  }
};

struct Queries : QueryTile {
  Rows o;        // Σ 2^(s − ref) · v
  PerRow total;  // Σ 2^(s − ref), over the keys of the lane
  PerRow ref;

  __device__ __forceinline__ void clear() {
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
      for (int n = 0; n < 16; ++n) o[m][n][0] = o[m][n][1] = 0;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        total[m][r] = 0.F;
        ref[m][r] = -1024.F;
      }
    }
  }
  // Moves the sums over the values to a higher reference.
  __device__ __forceinline__ void move(const __half2 (&by)[2]) {
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const __half2 by0 = low(by[m], by[m]), by1 = high(by[m], by[m]);
#pragma unroll
      for (int n = 0; n < 16; ++n) {
        o[m][n][0] = as_word(__hmul2(as_half2(o[m][n][0]), by0));
        o[m][n][1] = as_word(__hmul2(as_half2(o[m][n][1]), by1));
      }
    }
  }

  // --- From an SM to another ---

  __device__ __forceinline__ void give(const Handover& left) const {
    uint4* const to = left.of(static_cast<int>(blockIdx.x));
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int i = 0; i < 8; ++i)
        to[(8 * m + i) * 32] =
            make_uint4(o[m][2 * i][0], o[m][2 * i][1], o[m][2 * i + 1][0], o[m][2 * i + 1][1]);
    const auto four = [](const PerRow& v) {
      return make_uint4(__float_as_uint(v[0][0]), __float_as_uint(v[0][1]), __float_as_uint(v[1][0]),
                        __float_as_uint(v[1][1]));
    };
    to[16 * 32] = four(total);
    to[17 * 32] = four(ref);
    left.announce();
  }
  // Adds those of another SM.
  __device__ __forceinline__ void take(const Handover& left, int sm) {
    left.await(sm);
    const uint4* const from = left.of(sm);
    const uint4 a = from[16 * 32], b = from[17 * 32];
    const float its_total[4] = {__uint_as_float(a.x), __uint_as_float(a.y), __uint_as_float(a.z),
                                __uint_as_float(a.w)};
    const float its_ref[4] = {__uint_as_float(b.x), __uint_as_float(b.y), __uint_as_float(b.z),
                              __uint_as_float(b.w)};
    __half2 mine[2], its[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      float up[2][2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float to = fmaxf(ref[m][r], its_ref[2 * m + r]);
        up[0][r] = power(ref[m][r] - to);
        up[1][r] = power(its_ref[2 * m + r] - to);
        total[m][r] = fmaf(its_total[2 * m + r], up[1][r], total[m][r] * up[0][r]);
        ref[m][r] = to;
      }
      mine[m] = __floats2half2_rn(up[0][0], up[0][1]);
      its[m] = __floats2half2_rn(up[1][0], up[1][1]);
    }
    move(mine);
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const __half2 by0 = low(its[m], its[m]), by1 = high(its[m], its[m]);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const uint4 sums = from[(8 * m + i) * 32];
        std::uint32_t (&n0)[2] = o[m][2 * i], (&n1)[2] = o[m][2 * i + 1];
        n0[0] = as_word(__hfma2(as_half2(sums.x), by0, as_half2(n0[0])));
        n0[1] = as_word(__hfma2(as_half2(sums.y), by1, as_half2(n0[1])));
        n1[0] = as_word(__hfma2(as_half2(sums.z), by0, as_half2(n1[0])));
        n1[1] = as_word(__hfma2(as_half2(sums.w), by1, as_half2(n1[1])));
      }
    }
    left.taken(sm);
  }
};

// --- Products ---

// 32 queries by sixteen keys, summed on top of 1.5 · 2^23: the bits of that float plus an integer below 2^22
// are those of their sum, and no conversion is needed.
struct Products {
  std::uint32_t of[2][2][4];

  __device__ __forceinline__ void clear() {
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int n = 0; n < 2; ++n)
#pragma unroll
        for (std::uint32_t& v : of[m][n]) v = 0x4b400000U;
  }
};

// --- Softmax ---

// The weights of 32 queries by a tile of keys, as the A fragments of the products by the values.
struct Weights {
  std::uint32_t of[2][4][2];
};

// The softmax of a tile, step by step: sixteen keys at a time, eight for a lane.
class Softmax {
 public:
  // The reference is raised to kAbove more than the largest score once this one comes kNear below it: the
  // weights stay under 2^−kNear, their sums far from the end of the halves.
  static constexpr float kNear = 3.F, kAbove = 12.F;

  // The products by the keys 16k to 16k + 15 in the scale of the keys, and the largest of each row. scales:
  // for each eight keys, [scale, what cancels 1.5 · 2^23] of the two of the lane.
  __device__ __forceinline__ void score(const Products& products, int k, const uint4 (&scales)[2]) {
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int n = 0; n < 2; ++n) {
          const std::uint32_t (&p)[4] = products.of[m][n];
          s_[k][m][r][2 * n] =
              fmaf(__uint_as_float(p[2 * r]), __uint_as_float(scales[n].x), __uint_as_float(scales[n].z));
          s_[k][m][r][2 * n + 1] =
              fmaf(__uint_as_float(p[2 * r + 1]), __uint_as_float(scales[n].y), __uint_as_float(scales[n].w));
        }
        const float (&s)[4] = s_[k][m][r];
        const float top = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
        top_[m][r] = k == 0 ? top : fmaxf(top_[m][r], top);
      }
  }
  // How far the largest score of each row is above the reference.
  __device__ __forceinline__ void measure(const Queries& a) {
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      over_[m] = __floats2half2_rn(fmaf(top_[m][0], a.scale[m][0], -a.ref[m][0]),
                                   fmaf(top_[m][1], a.scale[m][1], -a.ref[m][1]));
      over_[m] = __hmax2(over_[m], other(over_[m], 1));
      over_[m] = __hmax2(over_[m], other(over_[m], 2));
    }
  }
  // Raises the references if a row needs it: `by` is then what the sums over the values must be multiplied
  // by.
  __device__ __forceinline__ bool raise(Queries& a, __half2 (&by)[2]) const {
    const __half2 near = __float2half2_rn(-kNear);
    const auto reached = [&](int m) { return as_word(__hmax2(over_[m], near)) != as_word(near); };
    if (!__any_sync(0xffffffffU, reached(0) || reached(1))) return false;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const float2 over = __half22float2(over_[m]);
      float to[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float up = fmaxf(rintf((r == 0 ? over.x : over.y) + kAbove), 0.F);
        to[r] = power(-up);
        a.ref[m][r] += up;
        a.total[m][r] *= to[r];
      }
      by[m] = __floats2half2_rn(to[0], to[1]);
    }
    return true;
  }
  // The weights of the keys 16k to 16k + 15, and their sums. pinned: what holds them back, see pin().
  __device__ __forceinline__ void weigh(Queries& a, int k, std::uint32_t pinned, Weights& to) const {
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float scale = __uint_as_float(__float_as_uint(a.scale[m][r]) ^ pinned);
        float w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = ptx::exp2_fast(fmaf(s_[k][m][r][i], scale, -a.ref[m][r]));
        a.total[m][r] += (w[0] + w[1]) + (w[2] + w[3]);
#pragma unroll
        for (int n = 0; n < 2; ++n)
          to.of[m][2 * k + n][r] = as_word(__floats2half2_rn(w[2 * n], w[2 * n + 1]));
      }
  }

 private:
  float s_[2][2][2][4];  // [16k][rows as PerRow][keys of the lane]
  PerRow top_;
  __half2 over_[2];
};

}  // namespace kirari::gpu::cuda::gmflow
