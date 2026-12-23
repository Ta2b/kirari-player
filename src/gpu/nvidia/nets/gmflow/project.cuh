// The projections of GMFlow's transformer, from the RTX 30 on (docs/engines.md): q, k and v of the tokens of
// a wave, in the order of the regions of nets/gmflow/windows.h, for nets/gmflow/window_attention.cuh.
//
// One block per SM. The weights stay in the registers, each warp has those of 16 channels of q, of k and of
// v, and the tokens go through shared memory, a tile of 32 after the other. The products read their operands
// one tick ahead, and the results of a tile are written during the products of the next one.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/resident.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/kernels/turns.cuh"
#include "gpu/nvidia/nets/gmflow/block.cuh"
#include "gpu/nvidia/nets/gmflow/windows.h"

namespace kirari::gpu::cuda::gmflow {

struct ProjectParams {
  const uint4* queries;  // [image][token][128] FP16
  const uint4* keys;     // the values too; read apart from the queries if kTwo
  uint4* q;              // of the wave, as AttentionParams reads them
  uint2 *k, *v;
  const uint4* weights;  // [warp][q, k and v: 2 n8 tiles each][8 k16 tiles by twos][32 lanes]
  const int* order;      // Cut::order, from the first tile of the wave
  int tiles;             // of an image, in the wave
  int tokens;            // of an image
  int images;
};

// --- Tokens ---

// The tiles of a block, in a ring of six: while one is read, the one that comes four later takes the place
// of the one that went two before.
template <bool kTwo>
class TokenRing {
 public:
  static constexpr unsigned kTiles = 6;
  static constexpr std::uint32_t kSide = kTiles * kTileBytes;  // of the keys, then of the queries
  static constexpr std::uint32_t kTurnsAt = (kTwo ? 2 : 1) * kSide, kBytes = kTurnsAt + 16;
  struct Operands {
    std::uint32_t of[kTwo ? 4 : 2][4];  // the A fragments of 32 rows: of the keys, then of the queries
  };

  __device__ __forceinline__ TokenRing(const ProjectParams& p, resident::Share mine, std::uint32_t shared)
      : p_(p), mine_(mine), shared_(shared), place_(shared), turns_(shared + kTurnsAt) {}

  // Asks for the first tiles; the first two are there at the end. meanwhile: other loads.
  template <typename Meanwhile>
  __device__ __forceinline__ void begin(const Meanwhile& meanwhile) {
    const Rows first[4] = {rows(0), rows(1), rows(2), rows(3)};
    ahead_ = rows(4);
    ask(0, first[0]);
    ask(1, first[1]);
    meanwhile();
    ask(2, first[2]);
    ask(3, first[3]);
    if (threadIdx.x == 0) ptx::sts128(shared_ + kTurnsAt, make_uint4(0, 0, 0, 0));
    ptx::cp_async_wait<2>();
    barrier();
  }
  // While the tile i is read.
  __device__ __forceinline__ void turn(unsigned i) {
    turns_.wait();
    ask(i + 4, ahead_);
    ahead_ = rows(i + 5);
    ptx::cp_async_wait<2>();
    turns_.done();
  }

  // Sixteen channels of the tile: 8 rows by a quarter of the lanes, on 8 channels.
  __device__ __forceinline__ void read(int c) {
    const unsigned lane = threadIdx.x & 31, group = lane / 8, row = lane % 8 + 8 * (group & 1);
    const std::uint32_t from = swizzled(place_ + row * 256, row, group >> 1);
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const std::uint32_t at =
          (from + static_cast<std::uint32_t>(m) * 16 * 256) ^ static_cast<std::uint32_t>(2 * c << 4);
      ptx::ldmatrix4(ready.of[m], at);
      if constexpr (kTwo) ptx::ldmatrix4(ready.of[2 + m], at + kSide);
    }
  }
  // Goes to the next tile.
  __device__ __forceinline__ void advance() {
    place_ = place_ == shared_ + (kTiles - 1) * kTileBytes ? shared_ : place_ + kTileBytes;
  }

  Operands ready;  // what was read

 private:
  // Two rows of a tile for each thread: whole lines.
  struct Rows {
    int image, token[2];
  };
  __device__ __forceinline__ Rows rows(unsigned i) const {
    const int tile = static_cast<int>(mine_.first + umin(i, mine_.count - 1)), image = tile / p_.tiles;
    const int* const order = p_.order + (tile - image * p_.tiles) * kTile + threadIdx.x / 16;
    return {image, {__ldg(order), __ldg(order + 16)}};
  }
  __device__ __forceinline__ void ask(unsigned i, const Rows& from) const {
    if (i < mine_.count) {
#pragma unroll
      for (unsigned half = 0; half < 2; ++half) {
        const int token = from.token[half] < 0 ? ~from.token[half] : from.token[half];
        const std::int64_t at =
            (static_cast<std::int64_t>(from.image) * p_.tokens + token) * 16 + threadIdx.x % 16;
        const unsigned row = threadIdx.x / 16 + 16 * half;
        const std::uint32_t to =
            swizzled(shared_ + i % kTiles * kTileBytes + row * 256, row, threadIdx.x % 16);
        ptx::cp_async16(to, p_.keys + at, true);
        if constexpr (kTwo) ptx::cp_async16(to + kSide, p_.queries + at, true);
      }
    }
    ptx::cp_async_commit();
  }

  const ProjectParams& p_;
  resident::Share mine_;
  std::uint32_t shared_, place_;  // of the ring, of the tile that is read
  Turns<kThreads> turns_;
  Rows ahead_;  // the next ones to ask for
};

// --- Results ---

// The 32 rows of a tile, 16 channels of q, of k and of v.
struct Projected {
  static constexpr int kParts = 6;
  std::uint32_t of[6][2][2];

  __device__ __forceinline__ void clear() {
#pragma unroll
    for (int n = 0; n < 6; ++n)
#pragma unroll
      for (int m = 0; m < 2; ++m) of[n][m][0] = of[n][m][1] = 0;
  }
  // Writes a sixth of them, as those of the tile `tile` of the wave.
  __device__ __forceinline__ void write(const ProjectParams& p, unsigned tile, int part) const {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int m = part & 1;
    if (part < 2) {  // q: a fragment
      p.q[static_cast<std::int64_t>(tile) * (kTile * 16) + (8 * static_cast<unsigned>(m) + warp) * 32 +
          lane] = make_uint4(of[0][m][0], of[0][m][1], of[1][m][0], of[1][m][1]);
      return;
    }
    // Eight bytes at a time: four channels of a row.
    const int n = part / 2 * 2;
    uint2* const to = (n == 2 ? p.k : p.v) + static_cast<std::int64_t>(tile) * (kTile * 32) + lane / 4 * 32 +
                      warp * 4 + (lane & 3);
#pragma unroll
    for (int r = 0; r < 2; ++r) to[(16 * m + 8 * r) * 32] = make_uint2(of[n][m][r], of[n + 1][m][r]);
  }
};

// --- The block ---

template <bool kTwo>
static __global__ void __launch_bounds__(kThreads, 1) project(ProjectParams p) {
  extern __shared__ unsigned char memory[];
  const resident::Share mine = resident::share(p.tiles * p.images);
  TokenRing<kTwo> tokens(p, mine, ptx::smem_u32(memory));
  std::uint32_t w[6][8][2];
  tokens.begin([&] {
#pragma unroll
    for (unsigned i = 0; i < 24; ++i) {
      const unsigned n = i % 6, k = i / 6;
      const uint4 v = __ldg(p.weights + (threadIdx.x / 32 * 24 + 4 * n + k) * 32 + (threadIdx.x & 31));
      w[n][2 * k][0] = v.x;
      w[n][2 * k][1] = v.y;
      w[n][2 * k + 1][0] = v.z;
      w[n][2 * k + 1][1] = v.w;
    }
  });
  Projected before;
  before.clear();
  tokens.read(0);
  for (unsigned i = 0; i < mine.count; ++i) {
    Projected to;
    to.clear();
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const auto now = tokens.ready;
      if (c == 3) tokens.turn(i);
      if (c == 7) tokens.advance();
      tokens.read((c + 1) % 8);
      if (c >= 1 && c <= Projected::kParts && i > 0) before.write(p, mine.first + i - 1, c - 1);
#pragma unroll
      for (int n = 0; n < 6; ++n)
#pragma unroll
        for (int m = 0; m < 2; ++m)
          ptx::mma_f16(to.of[n][m], now.of[kTwo && n < 2 ? 2 + m : m], w[n][c][0], w[n][c][1]);
    }
    before = to;
  }
#pragma unroll
  for (int part = 0; part < Projected::kParts; ++part) before.write(p, mine.first + mine.count - 1, part);
}

}  // namespace kirari::gpu::cuda::gmflow
