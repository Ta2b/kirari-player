// The projections of GMFlow's transformer, from the RTX 30 on (docs/engines.md): q, k and v of the tokens of
// a wave, in the order of the regions of nets/gmflow/windows.h, for nets/gmflow/window_attention.cuh. q and k
// are written in 8 bits, each token with its own scale; v, whose products are already merged, in f16.
//
// One block per SM. The weights stay in the registers, each warp has those of 16 channels of q, of k and of
// v, and the tokens go through shared memory, a tile of 32 after the other. The products read their operands
// one tick ahead, and the results of a tile are written during the products of the next one. The warps tell
// one another the largest value that each has in a row: the scale follows from that of the 128 channels.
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
  uint4 *q, *k;          // of the wave, as PackedTile
  uint2* v;              // [tile][32][128] FP16
  const uint4* weights;  // [warp][q, k and v: 2 n8 tiles each][8 k16 tiles by twos][32 lanes]
  const int* order;      // Cut::order, from the first tile of the wave
  int tiles;             // of an image, in the wave
  int tokens;            // of an image
  int images;
  float score;  // of q · k, in the scales of q
};

// --- Tokens ---

// The tiles of a block, in a ring of six: while one is read, the one that comes four later takes the place
// of the one that went two before.
template <bool kTwo>
class TokenRing {
 public:
  static constexpr unsigned kTiles = 6;
  static constexpr std::uint32_t kSide = kTiles * kTileBytes;  // of the keys, then of the queries
  static constexpr std::uint32_t kBytes = (kTwo ? 2 : 1) * kSide;
  struct Operands {
    std::uint32_t of[kTwo ? 4 : 2][4];  // the A fragments of 32 rows: of the keys, then of the queries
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
    ask(1, r1);
    meanwhile();
    ask(2, r2);
    ask(3, r3);
    ptx::cp_async_wait<2>();
  }
  // A turn, while the tile i is read: the one that comes two later is there, then another is asked for.
  __device__ __forceinline__ void refill(unsigned i, Turns<kThreads>& turns) {
    turns.wait();
    ptx::cp_async_wait<1>();
    turns.done();
    ask(i + 4, ahead_);
    ahead_ = next_rows(i + 5);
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
  Tile read_, coming_;            // the one that is read, the next one whose rows are looked up
  Rows ahead_;                    // the next ones to ask for
};

// --- Results ---

// What the warps tell one another, for two tiles in turn: [2][q then k][rows below 16, then the others][8
// rows][8 warps], the largest absolute value of a row and of the one eight further, by pairs.
inline constexpr std::uint32_t kLargestBytes = 4 * 8 * 8 * 4;

// The 32 rows of a tile, 16 channels of q, of k and of v: the four of a thread follow one another.
struct Projected {
  std::uint32_t of[6][2][2];
  __half2 inverse[4];  // 127 / the largest value of a row, as kLargestBytes

  __device__ __forceinline__ void clear() {
#pragma unroll
    for (int n = 0; n < 6; ++n)
#pragma unroll
      for (int m = 0; m < 2; ++m) of[n][m][0] = of[n][m][1] = 0;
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
    const __half2 top =
        __hmax2(__hmax2(larger(a.x, a.y), larger(a.z, a.w)), __hmax2(larger(b.x, b.y), larger(b.z, b.w)));
    // A row of nearly nothing: its inverse must stay a half.
    const float2 of_rows = __half22float2(__hmax2(top, __float2half2_rn(1.F / 256.F)));
    const std::uint32_t mine = resident::as_word(
        __floats2half2_rn(127.F * ptx::inverse_fast(of_rows.x), 127.F * ptx::inverse_fast(of_rows.y)));
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
      inverse[i] = resident::as_half2(__shfl_sync(0xffffffffU, mine, (lane & ~3U) + i));
  }

  // --- Writing ---

  // The part of q or of k, 8 bits: four channels of four rows. What a half between 1,024 and 2,048 adds to
  // 1,536 is an integer, whose last byte is that of its last bits.
  __device__ __forceinline__ std::uint32_t bytes(int part, int m, int r) const {
    const __half2 zero = __float2half2_rn(1536.F), by = inverse[2 * part + m],
                  both = r == 0 ? low(by, by) : high(by, by);
    const auto rounded = [&](int n) {
      return resident::as_word(__hfma2(resident::as_half2(of[2 * part + n][m][r]), both, zero));
    };
    return __byte_perm(rounded(0), rounded(1), 0x6420);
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
      at[warp % 2] = make_uint2(bytes(0, m, 0), bytes(0, m, 1));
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
          bytes(1, i / 2, i % 2);
    if (warp != 0) return;
    // A key of the padding has the score −∞, or nearly.
    const float by = none ? 0.F : scale(1, key_row());
    auto* const at = reinterpret_cast<float*>(to + kPackedScales) + g / 2 * 16 + 4 * t + g % 2;
    at[0] = by;
    at[2] = none ? -1e30F : -12582912.F * by;
  }
  // Half of the rows; eight bytes at a time: four channels of a row.
  __device__ __forceinline__ void write_values(const ProjectParams& p, unsigned tile, int m) const {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    uint2* const to =
        p.v + static_cast<std::int64_t>(tile) * (kTile * 32) + lane / 4 * 32 + warp * 4 + lane % 4;
#pragma unroll
    for (int r = 0; r < 2; ++r) to[(16 * m + 8 * r) * 32] = make_uint2(of[4][m][r], of[5][m][r]);
  }

 private:
  __device__ __forceinline__ static __half2 size(std::uint32_t v) {
    return resident::as_half2(v & 0x7fff7fffU);
  }
};

// --- The block ---

template <bool kTwo>
inline constexpr std::uint32_t kProjectBytes = TokenRing<kTwo>::kBytes + 2 * kLargestBytes + 16;

template <bool kTwo>
static __global__ void __launch_bounds__(kThreads, 1) project(ProjectParams p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800  // sm_75 has neither cp.async nor the shared memory
  extern __shared__ unsigned char memory[];
  const std::uint32_t shared = ptx::smem_u32(memory), largest = shared + TokenRing<kTwo>::kBytes,
                      count = largest + 2 * kLargestBytes;
  const resident::Share mine = resident::share(p.tiles * p.images);
  TokenRing<kTwo> tokens(p, mine, shared);
  Turns<kThreads> turns(count);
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
      for (int n = 0; n < 6; ++n)
#pragma unroll
        for (int m = 0; m < 2; ++m)
          ptx::mma_f16(to.of[n][m], now.of[kTwo && n < 2 ? 2 + m : m], w[n][c][0], w[n][c][1]);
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
#endif
}

}  // namespace kirari::gpu::cuda::gmflow
