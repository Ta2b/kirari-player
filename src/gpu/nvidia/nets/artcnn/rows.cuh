// Rows of an activation of ArtCNN between two layers (nets/artcnn/stream.cuh): what the lanes of a warp have
// of them after an mma, and how they go to the next layer.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/nets/artcnn/block.cuh"

namespace kirari::gpu::cuda::artcnn {

// --- Pairs of halves ---

__device__ __forceinline__ Four zeros() {
  return {as_half2(0U), as_half2(0U)};
}
__device__ __forceinline__ std::uint32_t minus(std::uint32_t a, std::uint32_t b) {
  return as_word(__hsub2(as_half2(a), as_half2(b)));
}
__device__ __forceinline__ std::uint32_t plus(std::uint32_t a, std::uint32_t b) {
  return as_word(__hadd2(as_half2(a), as_half2(b)));
}
// k · a + b
__device__ __forceinline__ std::uint32_t fma(float k, std::uint32_t a, std::uint32_t b) {
  return as_word(__hfma2(__float2half2_rn(k), as_half2(a), as_half2(b)));
}

// What two warps have of an mma: a word per row and tile.
struct Frag {
  std::uint32_t r[2];
  __device__ __forceinline__ void mma(const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    ptx::mma_f16(r, a, b0, b1);
  }
  __device__ __forceinline__ void mma(const std::uint32_t (&a)[2], std::uint32_t b) { ptx::mma_f16(r, a, b); }
};
__device__ __forceinline__ Four four(const Frag& a, const Frag& b, int h) {
  return {as_half2(a.r[h]), as_half2(b.r[h])};
}
// a, b = a + b, a − b
__device__ __forceinline__ void cross(Frag& a, Frag& b) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const std::uint32_t v = a.r[h];
    a.r[h] = plus(v, b.r[h]);
    b.r[h] = minus(v, b.r[h]);
  }
}

// The words of a lane among those of its warp: words of 32 lanes one after the other, by sixteen bytes.
__device__ __forceinline__ void load_words(std::uint32_t* to, int words, const uint4* from, int lane) {
#pragma unroll
  for (int i = 0; i < (words + 3) / 4; ++i) {
    const uint4 v = __ldg(from + i * 32 + lane);
    to[4 * i] = v.x;
    if (4 * i + 1 < words) to[4 * i + 1] = v.y;
    if (4 * i + 2 < words) to[4 * i + 2] = v.z;
    if (4 * i + 3 < words) to[4 * i + 3] = v.w;
  }
}

// The compiler would load everything as soon as it can, and run out of registers. What is loaded for some
// products waits, through `zero`, for the inputs of those before them.
struct Turn {
  std::uint32_t zero;
  std::uint32_t last = 0U;
  __device__ __forceinline__ void done(std::uint32_t v) { last = v; }
  // An address, once what was done is known: at | (last & zero).
  __device__ __forceinline__ std::uint32_t after(std::uint32_t at) const {
    std::uint32_t v;
    asm("lop3.b32 %0, %1, %2, %3, 0xf8;" : "=r"(v) : "r"(at), "r"(last), "r"(zero));
    return v;
  }
};

// --- Rows ---

// The pixels of a lane in a row of a unit: by column of the pairs, then by half of the mma, eight pairs
// apart.
struct Two {
  Four h[2];
};
struct Row {
  Two e[2];
};
// Rows above the image, or that nobody needs but must be numbers.
__device__ __forceinline__ void clear(Row& v) {
#pragma unroll
  for (int i = 0; i < 4; ++i) v.e[i >> 1].h[i & 1] = zeros();
}
// Zeros where a row and the columns of a warp are outside the image.
__device__ __forceinline__ void bound(Row& v, const Params& p, int row, int column, int pair) {
#pragma unroll
  for (int e = 0; e < 2; ++e)
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (!within(row, p.height) || !within(column + 2 * (pair + 8 * h) + e, p.width)) v.e[e].h[h] = zeros();
}
// Twice the positive ones, zero for the others: the weights before an activation are halved (pack()). Masks
// would take an instruction more, and a maximum the pipe of the products.
__device__ __forceinline__ __half2 positive(__half2 v) {
  std::uint32_t twice;
  asm("{ .reg .b32 a; abs.f16x2 a, %1; add.f16x2 %0, a, %1; }" : "=r"(twice) : "r"(as_word(v)));
  return as_half2(twice);
}
__device__ __forceinline__ void rectify(Two& v) {
#pragma unroll
  for (int h = 0; h < 2; ++h) v.h[h] = {positive(v.h[h].a), positive(v.h[h].b)};
}

// The last two rows of a unit, from a stage to the next, in registers.
struct Held {
  Row rows[2][kRows];  // by unit, or that of the turn first
  // The rows above those of a piece of strip: outside the image, or of no use.
  __device__ __forceinline__ Held() { forget(); }
  __device__ __forceinline__ Two get(int side, int r, int e) const { return rows[kShort ? 0 : side][r].e[e]; }
  __device__ __forceinline__ void put(int side, int r, int e, const Two& v) {
    rows[kShort ? 0 : side][r].e[e] = v;
  }
  __device__ __forceinline__ void forget() {
#pragma unroll
    for (int i = 0; i < 2 * kRows; ++i) clear(rows[i / kRows][i % kRows]);
  }
  // After a unit: the turn of the other one.
  __device__ __forceinline__ void turn() {
#pragma unroll
    for (int r = 0; r < (kShort ? kRows : 0); ++r) {
      const Row v = rows[0][r];
      rows[0][r] = rows[1][r];
      rows[1][r] = v;
    }
  }
};

// --- From a layer to the next one ---

// What the lanes of a warp give to the next layer: two rows of a unit, a column of the pairs at a time. A
// wide layer has them at the points of the rows, with the two rows above them, far and near: F(2, 3) at 0, 1,
// −1 and infinity.
template <class S>
struct Giver {
  std::uint32_t to[2];  // by half of the mma: what the lane has in the first run

  __device__ __forceinline__ Giver(const Block<S>& b, int activation, int n, int side, int half) {
    // An RTX 20 has no register left for what comes from the lane.
    const int lane = kShort ? again(b.lane) : b.lane, pair = (lane >> 2) + (S::kGroups == 2 ? 16 * half : 0),
              run = (S::kGroups == 1 ? 2 * half : 0) + (lane >> 1 & 1);
    const auto in =
        static_cast<unsigned>(run * (activation == kWide ? S::kLastRun : S::kRun) + 8 * (lane & 1));
#pragma unroll
    for (int h = 0; h < 2; ++h) to[h] = b.place(activation, n, side, pair + 8 * h) + in;
  }
  // The point i, for a half of the mma.
  __device__ __forceinline__ void point(int i, int h, int e, Four v) const {
    sts64(to[h] + e * S::kEights * S::kRun + S::plane(i), v);
  }
  // Two rows, that `held` then keeps for the next stage. rest: where the points 0 and infinity stay, if they
  // are to wait.
  __device__ __forceinline__ void rows(const Row (&v)[kRows], Held& held, int side,
                                       Row* rest = nullptr) const {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const Two far = held.get(side, 0, e), near = held.get(side, 1, e);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const Four one = v[0].e[e].h[h], two = v[1].e[e].h[h], ends[2]{far.h[h] - one, two - near.h[h]};
        point(1, h, e, near.h[h] + one);
        point(2, h, e, one - near.h[h]);
#pragma unroll
        for (int i = 0; i < 2; ++i)
          if (rest != nullptr)
            rest[i].e[e].h[h] = ends[i];
          else
            point(3 * i, h, e, ends[i]);
      }
#pragma unroll
      for (int r = 0; r < kRows; ++r) held.put(side, r, e, v[r].e[e]);
    }
    held.turn();
  }
  // A row as it is, for the last layer.
  __device__ __forceinline__ void plain(int r, int h, int e, const Two& row) const {
    sts64(to[h] + S::kLastFirst + r * S::kLastPlane + e * S::kEights * S::kLastRun, row.h[h]);
  }
};

// Where the lanes of an ldmatrix find the pair of columns `back` pairs before theirs in a unit. The rows, the
// other column and the other channels are at fixed distances.
template <class S>
__device__ __forceinline__ std::uint32_t reader(const Block<S>& b, int activation, int n, int side, int half,
                                                int back) {
  const int lane = again(b.lane), pair = (lane & 15) + (S::kGroups == 2 ? 16 * half : 0) - back;
  return b.near_place(activation, n, side, pair) +
         (lane >> 4) * (activation == kWide ? S::kLastRun : S::kRun);
}

}  // namespace kirari::gpu::cuda::artcnn
