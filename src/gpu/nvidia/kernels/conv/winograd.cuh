// A 3×3 of C inputs and C outputs, or fewer, by Winograd F(4, 3) on the rows and F(2, 3) on the columns
// (Lavin and Gray, arXiv:1509.09308; docs/cuda-kernels.md), in f16: 24 products for eight pixels, against 72
// for the direct sum. The sums stay short (C inputs instead of 9·C): the image is closer to the f32 one than
// that of the direct f16 kernels. The same 24 points give fifteen pixels of a 2×2, F(5, 2) on the rows and
// F(3, 2) on the columns, 60 products for the direct sum. This file holds what the kernels built on it share:
// the layers of kernels/conv/winograd_layer.cuh and kernels/conv/winograd_double.cuh, the blocks of SPAN
// (nets/span/resident.cuh).
//
// The transformed weights (192 KB at 64 channels) are too many to be read for each tile: they stay in the
// registers of one block per SM, three points per warp, and the tiles of kWidth × kHeight pixels go through
// shared memory. Two buffers take turns: while a tile is multiplied in one of them, in place, the tile before
// it leaves the other and the tile after it enters. Of the two warps of a scheduler, one moves data while
// the other multiplies (Plan). Shared memory is read and written 8 bytes at a time: a 4-byte access takes the
// memory pipe as long. From sm_86 on (cp.async, 100 KB of shared memory per block).
//
// The cells of a launch start at Params::top, at most its first row: a launch over whole cells wastes
// nothing, wherever its band starts. Its tensors may be rings of a few rows (resident::Ring): a band writes
// where the band before it did, and what it writes never leaves L2.

#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <vector>

#include "gpu/nvidia/kernels/conv/resident.cuh"

namespace kirari::gpu::cuda::winograd {

using resident::as_half2;
using resident::as_word;
using resident::copy16;
using resident::Four;
using resident::lds64;
using resident::lds64_words;
using resident::Ring;
using resident::sts64;
using resident::within;

// --- Geometry ---

inline constexpr int kPy = 6, kPx = 4, kPoints = kPy * kPx;  // the points of a cell, the pixels it reads
inline constexpr int kCells = 16;                            // of a tile, side by side: the rows of an mma
inline constexpr int kWarps = 8, kThreads = kWarps * 32, kOwn = kPoints / kWarps;
inline constexpr int kMaxTiles = 256;  // of a block: the size of the table of places
// The pixels that a cell of Taps × Taps weights gives, then a tile.
template <int Taps>
struct Cell {
  static constexpr int kHigh = kPy + 1 - Taps, kWide = kPx + 1 - Taps, kAcross = kCells * kWide;
};
inline constexpr int kCellH = Cell<3>::kHigh, kCellW = Cell<3>::kWide;  // of a 3×3
inline constexpr int kWidth = Cell<3>::kAcross, kHeight = Cell<3>::kHigh;

// Taps: a side of the weights, 3 or 2. Out: the outputs, at the head of the lines, as long as the inputs'.
template <int C, int Taps = 3, int Out = C>
struct Shape {
  static_assert((C == 48 || C == 64) && Out <= C && Out % 16 == 0);
  static constexpr int kInner = C / 16, kOut = Out / 8;  // k steps, n8 tiles
  static constexpr int kLine = C * 2;                    // bytes of a pixel or of a cell at one point
  static constexpr int kPlane = kCells * kLine, kBuffer = kPoints * kPlane;
  static constexpr int kPlaces = 2 * kBuffer;  // of the block's tiles, 4 bytes each
  static constexpr int kBias =
      kPlaces + kMaxTiles * 4;  // of the convolution, then the kernel's own, as halves
  static constexpr int kShared = kBias + 2 * kLine;
  static constexpr int kTapWords =
      (kInner * Taps * Taps * 2 + 3) / 4 * 4;  // of a lane's share of the weights
  // Where the inputs of the products keep the 16-byte piece c of cell r: the eight rows an ldmatrix reads
  // must fall on distinct banks.
  __host__ __device__ static constexpr int in(int r, int c) {
    if constexpr (C == 64) return r * kLine + ((c ^ (r & 7)) << 4);
    const int i = r * (kLine / 16) + c;
    return (i ^ (i >> 3 & 1)) << 4;
  }
  // Where their outputs keep the 32-byte piece c of cell r: four consecutive rows on distinct banks.
  __host__ __device__ static constexpr int out(int r, int c) {
    return r * kLine + ((C == 64 ? c ^ (r & 3) : c) << 5);
  }
};

// The channels a lane finds next to each other. Column i of an mma (its outputs or its inputs) goes to place
// order(i) of a line: the four values of a lane, in two n8 tiles or in the two halves of its inputs, then
// follow each other.
__host__ __device__ constexpr int order(int i) {
  return 16 * (i >> 4) + 4 * (i >> 1 & 3) + 2 * (i >> 3 & 1) + (i & 1);
}

struct Self {
  int warp, lane;
};

// --- Parameters ---

struct Params {
  const char* in = nullptr;
  Ring in_ring;
  const uint4* w = nullptr;  // pack
  const float* bias = nullptr;
  int fh = 0, fw = 0;  // the whole image: zeros around it
  int y0 = 0, y1 = 0;  // the rows to write
  int top = 0;         // the first row of the first cells, at most y0
  // share_tiles: the tiles of a block, one more for the first `rest` blocks; those of a column of the image,
  // and 2^32 over them, rounded up. A block that divided would start 500 cycles later.
  unsigned each = 0, rest = 0, high = 1, inverse = 0;
};

// --- Points ---

// The rows of a cell at the points 0, ±kA, ±kB and infinity, its columns at 0, ±1 and infinity. Their squares
// and the products of the transforms are exact in f16.
inline constexpr float kA = .75F, kB = 1.5F, kA2 = kA * kA, kB2 = kB * kB;
// The 24 points of the taps (rows, then columns): at infinity, the last one. In f32: with f16 steps the image
// would lose 0.6 to 2 dB.
template <int Taps>
__device__ __forceinline__ void weight_points(const float (&w)[Taps * Taps], float (&to)[kPoints]) {
  constexpr int kLast = Taps - 1;
#pragma unroll
  for (int x = 0; x < kPx; ++x) {
    float v[Taps];
#pragma unroll
    for (int r = 0; r < Taps; ++r) {
      const float even = Taps == 3 ? w[Taps * r] + w[Taps * r + kLast] : w[Taps * r];
      v[r] = x == 0   ? w[Taps * r]
             : x == 3 ? w[Taps * r + kLast]
                      : even + (x == 1 ? w[Taps * r + 1] : -w[Taps * r + 1]);
    }
    const float g = x == 1 || x == 2 ? .5F : 1.F;
    const float a = g / (2.F * kA2 * (kA2 - kB2)), b = g / (2.F * kB2 * (kB2 - kA2));
    const float at_a = (Taps == 3 ? fmaf(kA2, v[kLast], v[0]) : v[0]) * a;
    const float at_b = (Taps == 3 ? fmaf(kB2, v[kLast], v[0]) : v[0]) * b;
    to[x] = v[0] * (g / (kA2 * kB2));
    to[kPx + x] = fmaf(kA * a, v[1], at_a);
    to[2 * kPx + x] = fmaf(-kA * a, v[1], at_a);
    to[3 * kPx + x] = fmaf(kB * b, v[1], at_b);
    to[4 * kPx + x] = fmaf(-kB * b, v[1], at_b);
    to[5 * kPx + x] = v[kLast] * g;
  }
}

// --- Block ---

// The steps of a warp in a stage: the tile that has just been multiplied leaves (and is closed, for a kernel
// that does it in two steps), the next one is called, then transformed. A plan gives, one digit per step, the
// product each step comes before: 1, 2, 3, or 4 after them all.
__host__ __device__ constexpr int step(int plan, int i) {
  return (i == 0 ? plan / 1000 : i == 1 ? plan / 100 : i == 2 ? plan / 10 : plan) % 10 - 1;
}

// A thread of the block, and what it keeps in registers from one tile to the next. Own, the kernel's, gives:
//   source(x, y, piece)  the address of a piece of 8 channels of a pixel of the input;
//   entered(four)        four values of the input, once their activation is applied;
//   call(v, at, …)       if it has one: how its input comes in, in place of the copies below;
//   outside()            if it has one: the address of 16 bytes that stand for the input around the image, in
//                        place of zeros;
//   shift()              how far down and to the right the pixels that a cell reads go, none by default;
//   taps()               the address of its weights, p.w by default;
//   row_there(y, top)    whether the tile whose first row is top reads the row y, or zeros in its place: in
//   the
//                        image by default;
//   rows_around(top)     whether it reads all the rows around it, likewise;
//   kSums                1 or 2, the points whose sums have registers of their own (multiply);
//   kFree                whether the tiles away from the borders of the image do without the tests;
//   ask_constants()      its biases, read;
//   put_constants(read)  then left in shared memory (Shape::kBias);
//   leave(m, at)         the outputs of the tile at `at`, whose sums are in m;
//   close(m, at)         the second step, if kCloses.
template <int C, class Own, class Given, int Taps = 3, int Out = C>
struct Worker {
  using S = Shape<C, Taps, Out>;
  static constexpr int kCellH = Cell<Taps>::kHigh, kCellW = Cell<Taps>::kWide;
  static constexpr int kWidth = Cell<Taps>::kAcross, kHeight = kCellH;
  static constexpr int kPieces = S::kLine / 16;  // 16-byte pieces of a pixel

  const Given& p;
  unsigned char* const raw;
  const std::uint32_t base;
  const int tid, warp, lane;
  std::uint32_t b[kOwn][S::kInner][S::kOut][2];  // the weights of the three points of the warp

  __device__ __forceinline__ Worker(const Given& params, unsigned char* shared, int thread)
      : p(params),
        raw(shared),
        base(ptx::smem_u32(shared)),
        tid(thread),
        warp(thread >> 5),
        lane(thread & 31) {}
  __device__ __forceinline__ static int2 shift() { return make_int2(0, 0); }
  __device__ __forceinline__ const uint4* taps() const { return p.w; }
  __device__ __forceinline__ bool row_there(int y, int /*top*/) const { return within(y, p.fh); }
  __device__ __forceinline__ bool rows_around(int top) const { return top > 0 && top + kHeight < p.fh; }
  __device__ __forceinline__ const Own& own() const { return static_cast<const Own&>(*this); }
  __device__ __forceinline__ Own& own() { return static_cast<Own&>(*this); }

  // --- Places: the tiles of the block, one column of the image after the other ---
  __device__ __forceinline__ resident::Share tiles() const {
    return {blockIdx.x * p.each + umin(blockIdx.x, p.rest), p.each + (blockIdx.x < p.rest ? 1U : 0U)};
  }
  __device__ __forceinline__ int2 place(unsigned tile) const {
    const unsigned column = p.high == 1 ? tile : __umulhi(tile, p.inverse), row = tile - column * p.high;
    return make_int2(static_cast<int>(column) * kWidth, p.top + static_cast<int>(row) * kHeight);
  }
  __device__ __forceinline__ void put_places(resident::Share mine) const {
    for (unsigned i = tid; i < mine.count; i += kThreads) {
      const int2 at = place(mine.first + i);
      *reinterpret_cast<int*>(raw + S::kPlaces + 4 * i) = at.y * 65536 + at.x;
    }
  }
  __device__ __forceinline__ int2 where(int i) const {
    const int v = *reinterpret_cast<const int*>(raw + S::kPlaces + 4 * i);
    return make_int2(v & 0xffff, v >> 16);
  }
  // The weights leave 63 registers of the 255 at 64 channels: what a step derives from its thread is computed
  // again in each step, from an identifier the compiler may not take out of the loop.
  __device__ __forceinline__ Self self() const {
    int id;
    asm volatile("mov.u32 %0, %1;" : "=r"(id) : "r"(tid));
    return Self{id >> 5, id & 31};
  }

  // --- Inputs: a warp has two neighbouring cells, a lane four channels of one of them ---
  // The columns of six pixels a warp needs, six, or seven for a 2×2, come in the background, into planes that
  // their transform will fill: columns 0, 1 and 3 in the first cell, 2, 4 and 5 in the second; for a 2×2, 0
  // to 3 in the first, 4 to 6 in the second. Each store of the transform then depends on every read of the
  // line it replaces, and the warp needs no meeting point in between. A lane has 16 bytes of a line: of the
  // columns 0 to 3 for each row, of the others for every other row, or for three lanes out of four.
  __device__ __forceinline__ static std::uint32_t park(int warp, int c, int r) {
    int second = c == 2 || c >= 4, j = c == 0 || c == 2 ? 0 : c == 1 || c == 4 ? 1 : 3;
    if constexpr (Taps == 2) second = c >= 4, j = c == 6 ? 3 : c & 3;
    return static_cast<std::uint32_t>((2 * warp + second) * S::kLine + (r * kPx + j) * S::kPlane);
  }
  // The rows first to last − 1 of the tile; free: away from the borders of the image.
  __device__ __forceinline__ void call(std::uint32_t v, int2 at, int first, int last, bool free) const {
    constexpr bool kHalves = Taps == 3;  // two columns over the first four, not three
    const Self me = self();
    const int piece = me.lane & 7, c0 = me.lane >> 3;
    const int c1 = 4 + (kHalves ? c0 & 1 : c0), r1 = kHalves ? me.lane >> 4 : 0;
    const int2 shift = own().shift();
    const int x0 = at.x + 2 * kCellW * me.warp - 1 + shift.x, y0 = at.y - 1 + shift.y;
    const auto source = [&](int c, int r) { return own().source(x0 + c, y0 + r, piece); };
    const std::uint32_t to0 = v + park(me.warp, c0, 0) + (piece << 4);
    const std::uint32_t to1 = v + park(me.warp, c1, r1) + (piece << 4);
    // Zeros around the image, or what the kernel puts there.
    const auto copy = [&](std::uint32_t to, const char* from, bool ok) {
      if constexpr (requires(const Own& kernel) { kernel.outside(); })
        copy16(to, ok ? from : own().outside(), true);
      else
        copy16(to, from, ok);
    };
    const auto copies = [&](bool inside) {
      const bool ok0 = inside || within(x0 + c0, p.fw), ok1 = inside || within(x0 + c1, p.fw);
      const auto row = [&](int r) { return inside || own().row_there(y0 + r, at.y); };
#pragma unroll
      for (int r = first; r < last; ++r)
        copy(to0 + static_cast<std::uint32_t>(r * kPx * S::kPlane), source(c0, r), ok0 && row(r));
      if (kHalves || c0 < 3)
#pragma unroll
        for (int r = first; r < last; r += kHalves ? 2 : 1)
          copy(to1 + static_cast<std::uint32_t>(r * kPx * S::kPlane), source(c1, r + r1), ok1 && row(r + r1));
    };
    if (C == 64 || piece < kPieces) {
      if (free)
        copies(true);
      else
        copies(false);
    }
  }
  __device__ __forceinline__ void call(std::uint32_t v, int2 at) const {
    own().call(v, at, 0, kPy, Own::kFree && at.x > 0 && at.x + kWidth < p.fw && own().rows_around(at.y));
    ptx::cp_async_commit();
  }
  __device__ __forceinline__ void turn(std::uint32_t v) const {
    ptx::cp_async_wait<0>();
    __syncwarp();
    const Self me = self();
    const int second = me.lane >> 4, u = me.lane & 15;
    if (C != 64 && u >= C / 4) return;
    const std::uint32_t own_in =
        v + static_cast<std::uint32_t>(S::in(2 * me.warp + second, u >> 1) + ((u & 1) << 3));
    Four d[4][kPy];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      Four e[kPy];
      const std::uint32_t own_raw = v + park(me.warp, c + kCellW * second, 0) + (u << 3);
#pragma unroll
      for (int r = 0; r < kPy; ++r)
        e[r] = own().entered(lds64(own_raw + static_cast<std::uint32_t>(r * kPx * S::kPlane)));
      const Four t0 = fma(-kB2, e[2], e[4]), t1 = fma(-kB2, e[1], e[3]);
      const Four t2 = fma(-kA2, e[2], e[4]), t3 = fma(-kA2, e[1], e[3]);
      d[c][0] = fma(kA2 * kB2, e[0], fma(-kA2, e[2], t0));
      d[c][1] = fma(kA, t1, t0);
      d[c][2] = fma(-kA, t1, t0);
      d[c][3] = fma(kB, t3, t2);
      d[c][4] = fma(-kB, t3, t2);
      d[c][5] = fma(kA2 * kB2, e[1], fma(-kA2 - kB2, e[3], e[5]));
#pragma unroll
      for (int k = 0; k < kPy; ++k) {
        const std::uint32_t at = own_in + static_cast<std::uint32_t>(k * kPx * S::kPlane);
        if (c == 2) {
          sts64(at, d[0][k] - d[2][k]);
          sts64(at + S::kPlane, d[1][k] + d[2][k]);
          sts64(at + 2 * S::kPlane, d[2][k] - d[1][k]);
        }
        if (c == 3) sts64(at + 3 * S::kPlane, d[1][k] - d[3][k]);
      }
    }
  }

  // --- Start: the points of the taps, and the first tile ---
  // The 24 points hold 2.7 times the bytes of nine taps, six times those of four, and every SM reads them at
  // every launch: the taps alone come from L2. A step of 16 inputs is as large as a buffer: each warp
  // transforms its share of it, then takes its own points from what all the warps have left.
  // An SM takes some 16 KB of global reads at a time, in their order: the taps of a step are asked for one
  // step ahead, the first tile by thirds behind them, and it is transformed last. All asked for at once, the
  // taps of the first step would wait behind everything else.
  __device__ __forceinline__ bool maker() const { return S::kOut == kWarps || warp < S::kOut; }
  __device__ __forceinline__ void ask(uint4 (&taps)[S::kTapWords / 4], int k) const {
    const auto first = [](int step) { return (step * Taps * Taps * 2 + 3) / 4; };  // of those of a step
    if (maker())
#pragma unroll
      for (int i = 0; i < S::kTapWords / 4; ++i)
        if (i >= first(k) && i < first(k + 1)) taps[i] = ptx::ldg128(own().taps() + i * S::kOut * 32 + tid);
  }
  __device__ __forceinline__ static void points(const uint4 (&taps)[S::kTapWords / 4], int k,
                                                __half2 (&made)[kPoints][2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float w[2][Taps * Taps], to[2][kPoints];
#pragma unroll
      for (int t = 0; t < Taps * Taps; ++t) {
        const int word = (k * Taps * Taps + t) * 2 + i;
        const uint4& four = taps[word / 4];
        const float2 v = ptx::unpack_half2(word % 4 == 0   ? four.x
                                           : word % 4 == 1 ? four.y
                                           : word % 4 == 2 ? four.z
                                                           : four.w);
        w[0][t] = v.x;
        w[1][t] = v.y;
      }
      weight_points<Taps>(w[0], to[0]);
      weight_points<Taps>(w[1], to[1]);
#pragma unroll
      for (int j = 0; j < kPoints; ++j) made[j][i] = __floats2half2_rn(to[0][j], to[1][j]);
    }
  }
  // The first tile goes to the first buffer. Returns how many the block has.
  __device__ __forceinline__ int start() {
    const resident::Share mine = tiles();
    if (mine.count == 0) return 0;
    const auto constants = own().ask_constants();
    uint4 taps[S::kTapWords / 4];
    ask(taps, 0);
    own().put_constants(constants);
    put_places(mine);
    const std::uint32_t spare = base + S::kBuffer;
#pragma unroll
    for (int k = 0; k < S::kInner; ++k) {
      if (k + 1 < S::kInner) ask(taps, k + 1);
      __half2 made[kPoints][2];
      if (maker()) points(taps, k, made);
      if (k > 0) __syncthreads();
      if (maker())
#pragma unroll
        for (int j = 0; j < kPoints; ++j)
          sts64(spare + static_cast<std::uint32_t>(j * S::kPlane + tid * 8), as_word(made[j][0]),
                as_word(made[j][1]));
      if (k + 1 < S::kInner)
        own().call(base, place(mine.first), 2 * k, k + 2 < S::kInner ? 2 * k + 2 : kPy, false);
      __syncthreads();
#pragma unroll
      for (int q = 0; q < kOwn; ++q)
#pragma unroll
        for (int nt = 0; nt < S::kOut; ++nt) {
          const uint2 v = lds64_words(
              spare + static_cast<std::uint32_t>((warp * kOwn + q) * S::kPlane + (nt * 32 + lane) * 8));
          b[q][k][nt][0] = v.x;
          b[q][k][nt][1] = v.y;
        }
    }
    ptx::cp_async_commit();
    turn(base);
    __syncthreads();
    return static_cast<int>(mine.count);
  }

  // --- Products: the points From to To of the warp's three, in place ---
  // With two sets of sums, those of a point are stored during the first products of the next one: a store
  // reads its registers late when the other warps use the memory pipe, and products that took them again
  // would wait for it.
  template <int From, int To>
  __device__ __forceinline__ void multiply(std::uint32_t v) const {
    constexpr bool kApart = Own::kSums == 2;
    const Self me = self();
    v += static_cast<std::uint32_t>(me.warp * kOwn * S::kPlane);
    std::uint32_t a[2][4], acc[Own::kSums][S::kOut][2];
    const auto fetch = [&](int i) {
      ptx::ldmatrix4(
          a[i & 1], v + static_cast<std::uint32_t>(S::in(me.lane & 15, 2 * (i % S::kInner) + (me.lane >> 4)) +
                                                   i / S::kInner * S::kPlane));
    };
    // after: what must be computed first. Left to itself, the compiler gathers the stores.
    const auto store = [&](int q, int np, std::uint32_t after) {
      const auto& sums = acc[q % Own::kSums];
      const std::uint32_t none =
          after & static_cast<std::uint32_t>(me.warp >> 3);  // 0, which it does not know
      const std::uint32_t to = (v | none) + static_cast<std::uint32_t>(S::out(me.lane >> 2, np) +
                                                                       (me.lane & 3) * 8 + q * S::kPlane);
      sts64(to, sums[2 * np][0], sums[2 * np + 1][0]);
      sts64(to + 8 * S::kLine, sums[2 * np][1], sums[2 * np + 1][1]);
    };
    fetch(From * S::kInner);
#pragma unroll
    for (int q = From; q < To; ++q) {
      auto& sums = acc[q % Own::kSums];
#pragma unroll
      for (int k = 0; k < S::kInner; ++k) {
        const int i = q * S::kInner + k;
        if (i + 1 < To * S::kInner) fetch(i + 1);
#pragma unroll
        for (int nt = 0; nt < S::kOut; ++nt) {
          if (k == 0) sums[nt][0] = sums[nt][1] = 0U;
          ptx::mma_f16(sums[nt], a[i & 1], b[q][k][nt][0], b[q][k][nt][1]);
          if (kApart && k == 0 && q > From && nt % 2 == 1) store(q - 1, nt / 2, sums[nt - 1][0]);
        }
      }
      if (!kApart || q == To - 1)
#pragma unroll
        for (int np = 0; np < S::kOut / 2; ++np) store(q, np, 0U);
    }
  }

  // Ada sm_89+ / Blackwell sm_120+ FP8 E4M3 (QMMA.16832.F16.E4M3) variant of multiply() for C == 64:
  // packs pairs of k steps (k = 0,1 and k = 2,3) via cvt_f16x2_to_e4m3x2 to halve MMA instructions.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  template <int From, int To>
  __device__ __forceinline__ void multiply_fp8(std::uint32_t v) const {
    static_assert(S::kInner % 2 == 0, "FP8 K=32 requires even kInner");
    constexpr bool kApart = Own::kSums == 2;
    const Self me = self();
    v += static_cast<std::uint32_t>(me.warp * kOwn * S::kPlane);
    std::uint32_t a0[4], a1[4], acc[Own::kSums][S::kOut][2];
    const auto fetch_into = [&](std::uint32_t (&dst)[4], int q, int k) {
      ptx::ldmatrix4(dst, v + static_cast<std::uint32_t>(S::in(me.lane & 15, 2 * k + (me.lane >> 4)) +
                                                         q * S::kPlane));
    };
    const auto store = [&](int q, int np, std::uint32_t after) {
      const auto& sums = acc[q % Own::kSums];
      const std::uint32_t none = after & static_cast<std::uint32_t>(me.warp >> 3);
      const std::uint32_t to = (v | none) + static_cast<std::uint32_t>(S::out(me.lane >> 2, np) +
                                                                       (me.lane & 3) * 8 + q * S::kPlane);
      sts64(to, sums[2 * np][0], sums[2 * np + 1][0]);
      sts64(to + 8 * S::kLine, sums[2 * np][1], sums[2 * np + 1][1]);
    };
#pragma unroll
    for (int q = From; q < To; ++q) {
      auto& sums = acc[q % Own::kSums];
#pragma unroll
      for (int k = 0; k < S::kInner; k += 2) {
        fetch_into(a0, q, k);
        fetch_into(a1, q, k + 1);
        const std::uint32_t af[4]{
            ptx::cvt_f16x2_to_e4m3x2(a0[0], a0[1]),
            ptx::cvt_f16x2_to_e4m3x2(a0[2], a0[3]),
            ptx::cvt_f16x2_to_e4m3x2(a1[0], a1[1]),
            ptx::cvt_f16x2_to_e4m3x2(a1[2], a1[3]),
        };
#pragma unroll
        for (int nt = 0; nt < S::kOut; ++nt) {
          if (k == 0) sums[nt][0] = sums[nt][1] = 0U;
          const std::uint32_t bf0 = ptx::cvt_f16x2_to_e4m3x2(b[q][k][nt][0], b[q][k][nt][1]);
          const std::uint32_t bf1 = ptx::cvt_f16x2_to_e4m3x2(b[q][k + 1][nt][0], b[q][k + 1][nt][1]);
          ptx::mma_fp8_f16(sums[nt], af, bf0, bf1);
          if (kApart && k == 0 && q > From && nt % 2 == 1) store(q - 1, nt / 2, sums[nt - 1][0]);
        }
      }
      if (!kApart || q == To - 1)
#pragma unroll
        for (int np = 0; np < S::kOut / 2; ++np) store(q, np, 0U);
    }
  }
#endif

  // --- Outputs ---
  // Where the lane finds the points of its cell, 8 bytes in each plane.
  __device__ __forceinline__ static std::uint32_t sums(std::uint32_t m, Self me) {
    const int u = me.lane & 15;
    return m + static_cast<std::uint32_t>(S::out(2 * me.warp + (me.lane >> 4), u >> 2) + ((u & 3) << 3));
  }
  // The eight pixels of a 3×3, of the lane's cell from its 24 points: o[2 · row + column].
  __device__ __forceinline__ void turn_back(Four (&o)[kCellH * kCellW], std::uint32_t m, Self me) const {
    static_assert(Taps == 3);
    const Four bias = lds64(base + S::kBias + static_cast<std::uint32_t>((me.lane & 15) << 3));
    m = sums(m, me);
    Four r[2][kPy];
#pragma unroll
    for (int k = 0; k < kPy; ++k) {
      Four q[kPx];
#pragma unroll
      for (int j = 0; j < kPx; ++j) q[j] = lds64(m + static_cast<std::uint32_t>((k * kPx + j) * S::kPlane));
      if (k == 0 || k == kPy - 1) q[1] = q[1] + bias;  // for the first and the last row of pixels
      r[0][k] = q[0] + q[1] + q[2];
      r[1][k] = q[1] - q[2] - q[3];
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const Four s1 = r[c][1] + r[c][2], d1 = r[c][1] - r[c][2];
      const Four s2 = r[c][3] + r[c][4], d2 = r[c][3] - r[c][4];
      o[c] = r[c][0] + s1 + s2;
      o[2 + c] = fma(kB, d2, fma(kA, d1, bias));
      o[4 + c] = fma(kB2, s2, fma(kA2, s1, bias));
      o[6 + c] = fma(kB * kB2, d2, fma(kA * kA2, d1, r[c][5]));
    }
  }

  // --- Stages ---
  // Stage s of n + 1: tile s − 1 is multiplied, tile s − 2 leaves the other buffer and tile s enters it.
  template <int Plan>
  __device__ __forceinline__ void stage(int s, int n) {
    const std::uint32_t mine = base + static_cast<std::uint32_t>((s & 1) * S::kBuffer);
    const std::uint32_t other = base + static_cast<std::uint32_t>(((s & 1) ^ 1) * S::kBuffer);
    const bool busy = s >= 1 && s <= n;
    constexpr int out = step(Plan, 0), end = step(Plan, 1), in = step(Plan, 2), over = step(Plan, 3);
    constexpr bool closes = Own::kCloses;
    const auto steps = [&](int i) {
      if (i == out && s >= 2) own().leave(mine, where(s - 2));
      if constexpr (closes)
        if (i == end && s >= 2) own().close(mine, where(s - 2));
      if (i == in && s < n) call(mine, where(s));
      if (i == over && s < n) turn(mine);
    };
    constexpr auto stop = [](int i) { return i == out || (closes && i == end) || i == in || i == over; };
    constexpr int first = stop(1) ? 1 : stop(2) ? 2 : 3, second = first == 1 && stop(2) ? 2 : 3;
    steps(0);
    if (busy) multiply<0, first>(other);
    steps(first);
    if constexpr (first < 3) {
      if (busy) multiply<first, second>(other);
      steps(second);
    }
    if constexpr (second < 3) {
      if (busy) multiply<second, 3>(other);
      steps(3);
    }
  }
};

// The whole of a block, the body of a kernel. The first four warps follow plan A, the other four plan B.
template <int A, int B, class Block>
__device__ __forceinline__ void run(Block& block) {
  const int n = block.start();
  if (n == 0) return;
#pragma unroll 1
  for (int s = 1; s < n + 2; ++s) {
    if (block.warp < kWarps / 2)
      block.template stage<A>(s, n);
    else
      block.template stage<B>(s, n);
    __syncthreads();
  }
}

// Shares the tiles of a launch between its blocks. Returns how many: one per SM while the table of places
// holds their tiles.
template <int Taps = 3>
unsigned share_tiles(Params& p, int sms) {
  using Given = Cell<Taps>;
  p.high = static_cast<unsigned>((p.y1 - p.top + Given::kHigh - 1) / Given::kHigh);
  p.inverse = static_cast<unsigned>((std::uint64_t{1} << 32) / p.high + 1);
  const unsigned tiles = static_cast<unsigned>((p.fw + Given::kAcross - 1) / Given::kAcross) * p.high;
  const auto all = static_cast<unsigned>(sms);
  const unsigned blocks = all * ((tiles - 1) / (all * kMaxTiles) + 1);
  p.each = tiles / blocks;
  p.rest = tiles % blocks;
  return blocks;
}

// --- Weights ---

// The weights weight(output, tap, input), halves, as the lanes take them: the four inputs of a B fragment,
// for the steps of 16 inputs, then the taps, row after row, one after the other in fours of words.
// Channel(o): the output the place o of a line stands for.
template <int C, int Taps = 3, int Out = C, class Weight, class Channel>
inline std::vector<std::uint32_t> pack(const Weight& weight, const Channel& channel) {
  using S = Shape<C, Taps, Out>;
  std::vector<std::uint32_t> out(static_cast<std::size_t>(S::kTapWords) * S::kOut * 32);
  for (int tid = 0; tid < S::kOut * 32; ++tid) {
    const int o = channel(order(tid / 32 * 8 + tid % 32 / 4));
    for (int k = 0; k < S::kInner; ++k)
      for (int t = 0; t < Taps * Taps; ++t)
        for (int i = 0; i < 2; ++i) {
          const int c = 16 * k + tid % 4 * 2 + 8 * i, word = (k * Taps * Taps + t) * 2 + i;
          const std::uint32_t low = weight(o, t, c), high = weight(o, t, c + 1);
          out[(word / 4 * S::kOut * 32 + tid) * 4 + word % 4] = low | high << 16U;
        }
  }
  return out;
}

}  // namespace kirari::gpu::cuda::winograd
