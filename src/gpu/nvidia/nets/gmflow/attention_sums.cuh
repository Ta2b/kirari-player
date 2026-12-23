// The queries of a warp of the window attention (nets/gmflow/window_attention.cuh), their softmax and its
// sums: Σ p · v and Σ p over the keys met so far, for 32 queries.
//
// The softmax is done as the keys come: the exponentials are taken in base 2 (log2(e) / √128 is in the
// weights of q), from a reference kept 6 above the largest product so far, rounded to an integer, and the
// sums are moved to the new reference when it rises. They are never divided by the sum of the exponentials:
// the norm undoes any scale, its epsilon apart.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/resident.cuh"
#include "gpu/nvidia/nets/gmflow/block.cuh"
#include "gpu/nvidia/nets/gmflow/windows.h"

namespace kirari::gpu::cuda::gmflow {

using resident::as_half2, resident::as_word;

struct Scores {
  std::uint32_t of[2][4][2];  // the products of 32 queries by 32 keys, then their weights

  __device__ __forceinline__ void clear() {
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int n = 0; n < 4; ++n) of[m][n][0] = of[m][n][1] = 0;
  }
  // The keys from `keys` on do not count: −∞.
  __device__ __forceinline__ void hide(int keys) {
    const int t = static_cast<int>(threadIdx.x & 3);
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const std::uint32_t none =
          (8 * n + 2 * t < keys ? 0U : 0xffffU) | (8 * n + 2 * t + 1 < keys ? 0U : 0xffff0000U);
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int r = 0; r < 2; ++r) of[m][n][r] = (of[m][n][r] & ~none) | (0xfc00fc00U & none);
    }
  }
};

// --- Halves by pairs ---

__device__ __forceinline__ __half2 exp2(__half2 x) {
  __half2 y;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(*reinterpret_cast<std::uint32_t*>(&y)) : "r"(as_word(x)));
  return y;
}
__device__ __forceinline__ __half2 low(__half2 a, __half2 b) {
  return as_half2(__byte_perm(as_word(a), as_word(b), 0x5410));
}
__device__ __forceinline__ __half2 high(__half2 a, __half2 b) {
  return as_half2(__byte_perm(as_word(a), as_word(b), 0x7632));
}
__device__ __forceinline__ __half2 other(__half2 v, int lane) {
  return as_half2(__shfl_xor_sync(0xffffffffU, as_word(v), lane));
}

// --- Queries and sums ---

struct Queries {
  std::uint32_t q[2][8][4];   // the A fragments of 32 queries
  std::uint32_t o[2][16][2];  // Σ 2^(s − ref) · v, 32 rows × 128 channels as the products leave them
  __half2 total[2];           // Σ 2^(s − ref), of the rows g and g + 8, then g + 16 and g + 24
  __half2 ref[2];

  __device__ __forceinline__ void clear() {
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
      for (int n = 0; n < 16; ++n) o[m][n][0] = o[m][n][1] = 0;
      total[m] = __float2half2_rn(0.F);
      ref[m] = __float2half2_rn(-1024.F);
    }
  }
  // A sixteenth of the queries of a tile: a fragment, 16 bytes for each lane (nets/gmflow/project.cuh). None:
  // those of the first one, which are not read.
  __device__ __forceinline__ void load(const uint4* tiles, int tile, int i, std::uint32_t pinned) {
    const uint4 v = __ldg(tiles + static_cast<std::int64_t>(max(tile, 0)) * (kTileBytes / 16) +
                          ((threadIdx.x & 31) ^ pinned) + i * 32);
    std::uint32_t (&to)[4] = q[i / 8][i % 8];
    to[0] = v.x;
    to[1] = v.y;
    to[2] = v.z;
    to[3] = v.w;
  }
  // Moves the sums from their reference to a higher one.
  __device__ __forceinline__ void move(const __half2 (&to)[2]) {
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const __half2 by = exp2(__hsub2(ref[m], to[m]));
      total[m] = __hmul2(total[m], by);
      ref[m] = to[m];
#pragma unroll
      for (int n = 0; n < 16; ++n) {
        o[m][n][0] = as_word(__hmul2(as_half2(o[m][n][0]), low(by, by)));
        o[m][n][1] = as_word(__hmul2(as_half2(o[m][n][1]), high(by, by)));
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
    to[16 * 32] = make_uint4(as_word(total[0]), as_word(total[1]), as_word(ref[0]), as_word(ref[1]));
    left.announce();
  }
  // Adds those of another SM.
  __device__ __forceinline__ void take(const Handover& left, int sm) {
    left.await(sm);
    const uint4* const from = left.of(sm);
    const uint4 v = from[16 * 32];
    const __half2 its_total[2] = {as_half2(v.x), as_half2(v.y)}, its_ref[2] = {as_half2(v.z), as_half2(v.w)};
    const __half2 to[2] = {__hmax2(ref[0], its_ref[0]), __hmax2(ref[1], its_ref[1])};
    move(to);
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const __half2 by = exp2(__hsub2(its_ref[m], to[m])), by0 = low(by, by), by1 = high(by, by);
      total[m] = __hfma2(its_total[m], by, total[m]);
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

// --- Softmax ---

// In place, the products s into powers of two, added to the total: in parts, to lay between other products.
class Softmax {
 public:
  static constexpr int kParts = 7;

  __device__ __forceinline__ void part(int i, Queries& a, Scores& s) {
    if (i == 0) {
      largest(s);
    } else if (i == 1) {
      raise(a);
    } else if (i < 6) {
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          std::uint32_t& v = s.of[m][i - 2][r];
          v = as_word(exp2(__hsub2(as_half2(v), ref_[m][r])));
        }
    } else if (i == 6) {
      total(a, s);
    }
  }

 private:
  // The largest product of each row, over the keys of a thread and of the next one.
  __device__ __forceinline__ void largest(const Scores& s) {
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      __half2 top[2];
#pragma unroll
      for (int r = 0; r < 2; ++r)
        top[r] = __hmax2(__hmax2(as_half2(s.of[m][0][r]), as_half2(s.of[m][1][r])),
                         __hmax2(as_half2(s.of[m][2][r]), as_half2(s.of[m][3][r])));
      largest_[m] = __hmax2(low(top[0], top[1]), high(top[0], top[1]));
      largest_[m] = __hmax2(largest_[m], other(largest_[m], 1));
    }
  }
  // The new reference, and the sums moved to it.
  __device__ __forceinline__ void raise(Queries& a) {
    __half2 to[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      largest_[m] = __hmax2(largest_[m], other(largest_[m], 2));
      // Halves are integers from 1024 to 2048.
      const __half2 rounded = __hadd2(largest_[m], __float2half2_rn(1536.F));
      to[m] = __hmax2(a.ref[m], __hadd2(rounded, __float2half2_rn(6.F - 1536.F)));
    }
    if (__any_sync(0xffffffffU, as_word(to[0]) != as_word(a.ref[0]) || as_word(to[1]) != as_word(a.ref[1])))
      a.move(to);
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      ref_[m][0] = low(to[m], to[m]);
      ref_[m][1] = high(to[m], to[m]);
    }
  }
  __device__ __forceinline__ void total(Queries& a, const Scores& s) const {
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      __half2 sum[2];
#pragma unroll
      for (int r = 0; r < 2; ++r)
        sum[r] = __hadd2(__hadd2(as_half2(s.of[m][0][r]), as_half2(s.of[m][1][r])),
                         __hadd2(as_half2(s.of[m][2][r]), as_half2(s.of[m][3][r])));
      __half2 all = __hadd2(low(sum[0], sum[1]), high(sum[0], sum[1]));
      all = __hadd2(all, other(all, 1));
      all = __hadd2(all, other(all, 2));
      a.total[m] = __hadd2(a.total[m], all);
    }
  }

  __half2 largest_[2], ref_[2][2];
};

}  // namespace kirari::gpu::cuda::gmflow
