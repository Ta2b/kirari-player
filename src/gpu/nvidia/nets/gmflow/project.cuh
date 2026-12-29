// The projections of GMFlow's transformer (docs/cuda-kernels.md): what the two attentions of a block
// (nets/gmflow/window_attention.cuh) read of the tokens of a wave, in the order of the regions of
// nets/gmflow/windows.h. The queries of the second one are missing: the first one leaves them.
//
// The keys are the tokens themselves, the same for both: q · Wk t is Wkᵀ q · t, and the weights of the
// queries have Wkᵀ in them. A constant is taken off each channel of theirs, which changes no softmax and
// leaves more of the eight bits to the rest. Queries and keys are written in 8 bits, each token with its own
// scale; the values, whose products are already merged, in f16.
//
// One block per SM. The weights stay in the registers, each warp has those of 16 channels of the queries and
// of both values, and the tokens go through shared memory, a tile of 32 after the other. The products read
// their operands one tick ahead, and the results of a tile are written during the products of the next one.
// The warps tell one another the largest value that each has in a row: the scale follows from that of the 128
// channels.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/resident.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/kernels/turns.cuh"
#include "gpu/nvidia/nets/gmflow/block.cuh"
#include "gpu/nvidia/nets/gmflow/windows.h"

namespace kirari::gpu::cuda::gmflow {

// Of a lane, 16 bytes at a time: the products of the queries, then of the two values, two n8 tiles each, by
// the eight k16 tiles, that of the warp first; then what is taken off its channels of the keys.
inline constexpr unsigned kProductWeights = 24, kProjectWeights = kProductWeights + 1;

struct ProjectParams {
  const uint4* x;        // the tokens: [image][token][128] FP16
  uint4 *q, *k;          // of the wave, packed
  uint2* v[2];           // of the self then of the cross-attention, [tile][32][128] FP16
  const uint4* weights;  // [warp][kProjectWeights][32 lanes]
  const int* order;      // Cut::order, from the first tile of the wave
  int tiles;             // of an image, in the wave
  int tokens;            // of an image
  int images;
  float score;  // of q · k, in the scales of q
};

// --- Tokens ---

// The tiles of a block, in a ring of six: while one is read, the one that comes four later takes the place
// of the one that went two before.
class TokenRing {
 public:
  static constexpr unsigned kTiles = 6;
  static constexpr std::uint32_t kBytes = kTiles * kTileBytes;
  struct Operands {
    std::uint32_t of[2][4];  // the A fragments of 32 rows
  };

  __device__ __forceinline__ TokenRing(const ProjectParams& p, resident::Share mine, std::uint32_t shared)
      : p_(p),
        mine_(mine),
        shared_(shared),
        place_(shared),
        read_(p, static_cast<int>(mine.first)),
        coming_(read_) {}

  // Asks for the first tiles; the first two are there after the barrier that follows. meanwhile: other loads.
  template <typename Meanwhile>
  __device__ __forceinline__ void begin(const Meanwhile& meanwhile) {
    const Rows r0 = next_rows(0), r1 = next_rows(1), r2 = next_rows(2), r3 = next_rows(3);
    ahead_ = next_rows(4);
    ask(0, r0);
    bring(0);
    ask(1, r1);
    bring(1);
    meanwhile();
    ask(2, r2);
    bring(2);
    ask(3, r3);
    ptx::cp_async_wait<2>();
  }
  // A turn, while the tile i is read: the one that comes two later is there, then another is asked for.
  __device__ __forceinline__ void refill(unsigned i, Turns<kThreads>& turns) {
    turns.wait();
    bring(i + 3);
    ptx::cp_async_wait<1>();
    turns.done();
    ask(i + 4, ahead_);
    ahead_ = next_rows(i + 5);
  }

  // Sixteen channels of the tile: 8 rows by a quarter of the lanes, on 8 channels. Those of the warp come
  // first.
  __device__ __forceinline__ void read(int c) {
    const unsigned lane = threadIdx.x & 31, group = lane / 8, row = lane % 8 + 8 * (group & 1);
    const std::uint32_t from =
        swizzled(place_ + row * 256, row, group >> 1) ^ ((static_cast<unsigned>(c) ^ threadIdx.x / 32) << 5);
#pragma unroll
    for (int m = 0; m < 2; ++m) ptx::ldmatrix4(ready.of[m], from + static_cast<std::uint32_t>(m) * 16 * 256);
  }
  // The token of a row of the tile that is read, in its image; negative: padding.
  __device__ __forceinline__ int token(unsigned row) const { return __ldg(read_.order(p_) + row); }
  // Goes to the next tile.
  __device__ __forceinline__ void advance() {
    place_ = place_ == shared_ + (kTiles - 1) * kTileBytes ? shared_ : place_ + kTileBytes;
    read_.advance(p_);
  }

  Operands ready;  // what was read

 private:
  // A tile of the wave.
  struct Tile {
    int image, tile;

    __device__ __forceinline__ Tile(const ProjectParams& p, int i)
        : image(i / p.tiles), tile(i - image * p.tiles) {}
    __device__ __forceinline__ const int* order(const ProjectParams& p) const {
      return p.order + tile * kTile;
    }
    __device__ __forceinline__ void advance(const ProjectParams& p) {
      const bool last = tile + 1 == p.tiles;
      tile = last ? 0 : tile + 1;
      image += last ? 1 : 0;
    }
  };
  // Two rows of a tile for each thread: whole lines.
  struct Rows {
    int image, token[2];
  };
  // Of the i-th tile, or of the last one once more.
  __device__ __forceinline__ Rows next_rows(unsigned i) {
    const int* const order = coming_.order(p_) + threadIdx.x / 16;
    const Rows out{coming_.image, {__ldg(order), __ldg(order + 16)}};
    if (i + 1 < mine_.count) coming_.advance(p_);
    return out;
  }
  __device__ __forceinline__ void ask(unsigned i, const Rows& from) {
    if (i < mine_.count) {
#pragma unroll
      for (unsigned half = 0; half < 2; ++half) {
        const int token = from.token[half] < 0 ? ~from.token[half] : from.token[half];
        const std::int64_t at =
            (static_cast<std::int64_t>(from.image) * p_.tokens + token) * 16 + threadIdx.x % 16;
        coming_rows_[half].ask(place_of(i, half), p_.x + at);
      }
    }
    ptx::cp_async_commit();
  }
  // The end of the copy (ptx::Copy16).
  __device__ __forceinline__ void bring(unsigned i) const {
#pragma unroll
    for (unsigned half = 0; half < 2; ++half) coming_rows_[half].bring(place_of(i, half));
  }
  __device__ __forceinline__ std::uint32_t place_of(unsigned i, unsigned half) const {
    const unsigned row = threadIdx.x / 16 + 16 * half;
    return swizzled(shared_ + i % kTiles * kTileBytes + row * 256, row, threadIdx.x % 16);
  }

  const ProjectParams& p_;
  resident::Share mine_;
  std::uint32_t shared_, place_;  // of the ring, of the tile that is read
  Tile read_, coming_;            // the one that is read, the next one whose rows are looked up
  Rows ahead_;                    // the next ones to ask for
  ptx::Copy16 coming_rows_[2];    // the last ones asked for
};

// --- Results ---

// What the warps tell one another, for two tiles in turn: [2][queries then keys][rows below 16, then the
// others][8 rows][8 warps], the largest absolute value of a row and of the one eight further, by pairs.
inline constexpr std::uint32_t kLargestBytes = 4 * 8 * 8 * 4;

// The 32 rows of a tile, 16 channels of the queries, of the keys, of the values of the self- and of the
// cross-attention: the four of a thread follow one another.
struct Projected {
  std::uint32_t of[8][2][2];
  __half2 inverse[4];  // to_bytes() of the rows, as kLargestBytes

  __device__ __forceinline__ void clear() {
#pragma unroll
    for (int n = 0; n < 8; ++n)
#pragma unroll
      for (int m = 0; m < 2; ++m) of[n][m][0] = of[n][m][1] = 0;
  }
  // The keys: what the warp reads of its channels, less their centres.
  __device__ __forceinline__ void keep(const TokenRing::Operands& tokens, const __half2 (&centre)[2]) {
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int r = 0; r < 2; ++r)
          of[2 + n][m][r] =
              resident::as_word(__hsub2(resident::as_half2(tokens.of[m][2 * n + r]), centre[n]));
  }

  // --- Scales ---

  __device__ __forceinline__ void tell(std::uint32_t largest) const {
    const unsigned lane = threadIdx.x & 31;
    std::uint32_t mine = 0;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
      __half2 row[2];
#pragma unroll
      for (int r = 0; r < 2; ++r)
        row[r] = __hmax2(size(of[i / 2 * 2][i % 2][r]), size(of[i / 2 * 2 + 1][i % 2][r]));
      __half2 top = __hmax2(low(row[0], row[1]), high(row[0], row[1]));
      top = __hmax2(top, other(top, 1));
      top = __hmax2(top, other(top, 2));
      if (i == lane % 4) mine = resident::as_word(top);
    }
    const std::uint32_t to = largest + (lane % 4 * 8 + lane / 4) * 32 + threadIdx.x / 32 * 4;
    asm volatile("st.shared.u32 [%0], %1;" ::"r"(to), "r"(mine) : "memory");
  }
  // Once every warp has told.
  __device__ __forceinline__ void hear(std::uint32_t largest) {
    const unsigned lane = threadIdx.x & 31;
    const std::uint32_t from = largest + (lane % 4 * 8 + lane / 4) * 32;
    const uint4 a = ptx::lds128(from), b = ptx::lds128(from + 16);
    const auto larger = [](std::uint32_t x, std::uint32_t y) {
      return __hmax2(resident::as_half2(x), resident::as_half2(y));
    };
    const std::uint32_t mine = resident::as_word(to_bytes(
        __hmax2(__hmax2(larger(a.x, a.y), larger(a.z, a.w)), __hmax2(larger(b.x, b.y), larger(b.z, b.w)))));
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
      inverse[i] = resident::as_half2(__shfl_sync(0xffffffffU, mine, (lane & ~3U) + i));
  }

  // --- Writing ---

  // The part of the queries or of the keys: four channels of four rows.
  __device__ __forceinline__ std::uint32_t four(int part, int m, int r) const {
    const __half2 by = inverse[2 * part + m];
    return bytes(of[2 * part][m][r], of[2 * part + 1][m][r], r == 0 ? low(by, by) : high(by, by));
  }
  __device__ __forceinline__ float scale(int part, unsigned row) const {
    // Both are read before the choice: an address known at run time would put them in memory.
    const std::uint32_t first = resident::as_word(inverse[2 * part]),
                        second = resident::as_word(inverse[2 * part + 1]);
    const float2 both = __half22float2(resident::as_half2(row < 16 ? first : second));
    return ptx::inverse_fast(row / 8 % 2 == 0 ? both.x : both.y);
  }
  __device__ __forceinline__ void write_queries(const ProjectParams& p, unsigned tile) const {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    uint4* const to = p.q + static_cast<std::int64_t>(tile) * (kPackedBytes / 16);
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      auto* const at = reinterpret_cast<uint2*>(to + (4 * static_cast<unsigned>(m) + warp / 2) * 32 + lane);
      at[warp % 2] = make_uint2(four(0, m, 0), four(0, m, 1));
    }
    if (warp == 0)
      reinterpret_cast<float*>(to + kPackedScales)[lane] = p.score * scale(0, lane / 4 + lane % 4 * 8);
  }
  // none: the key of the row key_row() is padding.
  __device__ __forceinline__ static unsigned key_row() {
    const unsigned lane = threadIdx.x & 31;
    return lane / 4 + 8 * (lane % 4);
  }
  __device__ __forceinline__ void write_keys(const ProjectParams& p, unsigned tile, bool none) const {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x & 31, g = lane / 4, t = lane % 4;
    uint4* const to = p.k + static_cast<std::int64_t>(tile) * (kPackedBytes / 16);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      reinterpret_cast<std::uint32_t*>(to + warp * 32 + g + 8 * static_cast<unsigned>(i))[t] =
          four(1, i / 2, i % 2);
    if (warp != 0) return;
    // A key of the padding has the score −∞, or nearly.
    const float by = none ? 0.F : scale(1, key_row());
    auto* const at = reinterpret_cast<float*>(to + kPackedScales) + g / 2 * 16 + 4 * t + g % 2;
    at[0] = by;
    at[2] = none ? -1e30F : -12582912.F * by;
  }
  // Half of the rows, for both attentions; eight bytes at a time: four channels of a row.
  __device__ __forceinline__ void write_values(const ProjectParams& p, unsigned tile, int m) const {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      uint2* const to =
          p.v[i] + static_cast<std::int64_t>(tile) * (kTile * 32) + lane / 4 * 32 + warp * 4 + lane % 4;
#pragma unroll
      for (int r = 0; r < 2; ++r)
        to[(16 * m + 8 * r) * 32] = make_uint2(of[4 + 2 * i][m][r], of[5 + 2 * i][m][r]);
    }
  }
};

// --- The block ---

inline constexpr std::uint32_t kProjectBytes = TokenRing::kBytes + 2 * kLargestBytes + 16;

static __global__ void __launch_bounds__(kThreads, 1) project(ProjectParams p) {
  extern __shared__ unsigned char memory[];
  const std::uint32_t shared = ptx::smem_u32(memory), largest = shared + TokenRing::kBytes,
                      count = largest + 2 * kLargestBytes;
  const resident::Share mine = resident::share(p.tiles * p.images);
  TokenRing tokens(p, mine, shared);
  Turns<kThreads> turns(count);
  std::uint32_t w[6][8][2];
  __half2 centre[2];
  tokens.begin([&] {
    const uint4* const from = p.weights + threadIdx.x / 32 * kProjectWeights * 32 + (threadIdx.x & 31);
#pragma unroll
    for (unsigned i = 0; i < kProductWeights; ++i) {
      const unsigned n = i % 6, k = i / 6;
      const uint4 v = __ldg(from + (4 * n + k) * 32);
      w[n][2 * k][0] = v.x;
      w[n][2 * k][1] = v.y;
      w[n][2 * k + 1][0] = v.z;
      w[n][2 * k + 1][1] = v.w;
    }
    const uint4 v = __ldg(from + kProductWeights * 32);
    centre[0] = resident::as_half2(v.x);
    centre[1] = resident::as_half2(v.y);
  });
  if (threadIdx.x == 0) ptx::sts128(count, make_uint4(0, 0, 0, 0));
  barrier();
  Projected before;
  before.clear();
  int key = 0;  // of the tile before, as Projected::key_row()
  tokens.read(0);
  for (unsigned i = 0; i < mine.count; ++i) {
    Projected to;
    to.clear();
    // Those of the tile before have been read since: a turn has gone by.
    const std::uint32_t told = largest + (i & 1) * kLargestBytes;
    const int next_key = tokens.token(Projected::key_row());
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const auto now = tokens.ready;
      if (c == 0) to.keep(now, centre);
      if (c == 3) tokens.refill(i, turns);
      if (c == 7) tokens.advance();
      tokens.read((c + 1) % 8);
      if (c == 1) {
        before.tell(told);
        turns.done();
      }
      if (i > 0) {
        const unsigned tile = mine.first + i - 1;
        if (c == 2) before.write_values(p, tile, 0);
        if (c == 3) before.write_values(p, tile, 1);
        if (c == 4) before.hear(told);
        if (c == 5) before.write_queries(p, tile);
        if (c == 6) before.write_keys(p, tile, key < 0);
      }
#pragma unroll
      for (int half = 0; half < kHalves; ++half)
#pragma unroll
        for (int n = 0; n < 6; ++n)
#pragma unroll
          for (int m = 0; m < 2; ++m)
            multiply(to.of[n < 2 ? n : n + 2][m], now.of[m], w[n][c][0], w[n][c][1], half);
    }
    before = to;
    key = next_key;
  }
  const unsigned tile = mine.first + mine.count - 1;
  const std::uint32_t told = largest + (mine.count & 1) * kLargestBytes;
  before.write_values(p, tile, 0);
  before.write_values(p, tile, 1);
  before.tell(told);
  barrier();
  before.hear(told);
  before.write_queries(p, tile);
  before.write_keys(p, tile, key < 0);
}

}  // namespace kirari::gpu::cuda::gmflow
