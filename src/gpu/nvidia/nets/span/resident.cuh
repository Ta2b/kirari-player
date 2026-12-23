// The 3×3 of the native SPAN's blocks by Winograd F(4, 3) on the rows and F(2, 3) on the columns (Lavin and
// Gray, arXiv:1509.09308; docs/engines.md), in f16: 24 products for eight pixels, against 48 for the vertical
// transform of nets/span/wino.cuh and 72 for the direct sum. The sums stay short (C inputs instead of 9·C):
// the image is closer to the f32 one than that of the other f16 kernels.
//
// The transformed weights (192 KB at 64 channels) are too many to be read for each tile: they stay in the
// registers of one block per SM, three points per warp, and the tiles of kWidth × kHeight pixels go through
// shared memory. Two buffers take turns: while a tile is multiplied in one of them, in place, the tile before
// it leaves the other and the tile after it enters. Of the two warps of a scheduler, one moves data while
// the other multiplies (Plan). Shared memory is read and written 8 bytes at a time: a 4-byte access takes the
// memory pipe as long. From sm_86 on (cp.async, 100 KB of shared memory per block).
//
// The cells of a layer start one row above those of the layer it reads (Params::top): in the bands of
// nets/span/resident.cu, each layer then finishes one row before the one it reads, like the direct 3×3, not a
// cell. Its tensors may be rings of a few rows (Ring): a band writes where the band before it did, and what
// it writes never leaves L2.

#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <vector>

#include "gpu/nvidia/nets/span/native.cuh"

namespace kirari::gpu::cuda::span_native::resident {

// --- Geometry ---

inline constexpr int kWidth = 32, kHeight = 4;               // the pixels of a tile
inline constexpr int kCellH = 4, kCellW = 2;                 // the pixels of a Winograd cell
inline constexpr int kCells = kWidth / kCellW;               // the sixteen rows of an mma
inline constexpr int kPy = 6, kPx = 4, kPoints = kPy * kPx;  // the points of a cell
inline constexpr int kWarps = 8, kThreads = kWarps * 32, kOwn = kPoints / kWarps;
inline constexpr int kMaxTiles = 256;  // of a block: the size of the table of places

template <int C>
struct Shape {
  static_assert(C == 48 || C == 64);
  static constexpr int kInner = C / 16, kOut = C / 8;  // k steps, n8 tiles
  static constexpr int kLine = C * 2;                  // bytes of a pixel or of a cell at one point
  static constexpr int kPlane = kCells * kLine, kBuffer = kPoints * kPlane;
  static constexpr int kPlaces = 2 * kBuffer;            // of the block's tiles, 4 bytes each
  static constexpr int kBias = kPlaces + kMaxTiles * 4;  // of the convolution, then of the gate, as halves
  static constexpr int kShared = kBias + 2 * kLine;
  static constexpr int kTapWords = (kInner * 9 * 2 + 3) / 4 * 4;  // of a lane's share of the weights
  // Where the inputs of the products keep the 16-byte piece c of cell r: the eight rows an ldmatrix reads
  // must fall on distinct banks.
  __host__ __device__ static constexpr int in(int r, int c) {
    if constexpr (C == 64) return r * kLine + ((c ^ (r & 7)) << 4);
    const int i = r * (kLine / 16) + c;
    return (i ^ (i >> 3 & 1)) << 4;
  }
  // Where the gate keeps, in the lines of a warp, the 16-byte piece c (those of the second cell follow those
  // of the first) of the pixel i of its cells: the eight pixels on distinct banks too.
  __host__ __device__ static constexpr std::uint32_t pixel(int i, int c) {
    if constexpr (C == 64)
      return static_cast<std::uint32_t>(i * kPlane + (c >> 3) * kLine + (((c ^ i) & 7) << 4));
    return static_cast<std::uint32_t>(c * kPlane + ((c + i) & 7) * 16);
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

// The tiles of a block, out of all those the grid shares. In 32 bits: the products stay far below 2^32, and a
// 64-bit division would be felt at each launch.
struct Share {
  unsigned first, count;
};
__device__ __forceinline__ Share share(int tiles) {
  const unsigned all = static_cast<unsigned>(tiles), first = blockIdx.x * all / gridDim.x;
  return {first, (blockIdx.x + 1) * all / gridDim.x - first};
}

// --- Parameters ---

// The rows of a tensor in memory: row y at y − origin, modulo rows. origin: less than two turns above every
// row the launch reads or writes.
struct Ring {
  int rows = 0, origin = 0;
  __device__ __forceinline__ unsigned at(int y) const {
    const auto from = static_cast<unsigned>(y - origin);
    return umin(from, from - static_cast<unsigned>(rows));
  }
};

struct Params {
  const char* in = nullptr;    // NHWC, C halves per pixel
  const char* skip = nullptr;  // the gate's x; may be out: a tile reads its own pixels before it writes them
  char* out = nullptr;
  Ring in_ring, skip_ring, out_ring;
  const uint4* w = nullptr;  // pack
  const float* bias = nullptr;
  const uint4* w1 = nullptr;  // pack_gate
  const float* b1 = nullptr;
  int fh = 0, fw = 0;  // the whole image: zeros around it
  int y0 = 0, y1 = 0;  // the rows of out to write
  int top = 0;         // the first row of the first cells, at most y0
};

// --- Halves by fours ---

struct Four {
  __half2 a, b;
};
__device__ __forceinline__ __half2 as_half2(std::uint32_t v) {
  return *reinterpret_cast<const __half2*>(&v);
}
__device__ __forceinline__ std::uint32_t as_word(__half2 v) {
  return *reinterpret_cast<const std::uint32_t*>(&v);
}
__device__ __forceinline__ void sts64(std::uint32_t at, std::uint32_t a, std::uint32_t b) {
  asm volatile("st.shared.v2.u32 [%0], {%1,%2};" ::"r"(at), "r"(a), "r"(b) : "memory");
}
__device__ __forceinline__ void sts64(std::uint32_t at, Four v) {
  sts64(at, as_word(v.a), as_word(v.b));
}
__device__ __forceinline__ uint2 lds64_words(std::uint32_t at) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(at));
  return v;
}
__device__ __forceinline__ Four lds64(std::uint32_t at) {
  const uint2 v = lds64_words(at);
  return {as_half2(v.x), as_half2(v.y)};
}
__device__ __forceinline__ Four operator+(Four x, Four y) {
  return {__hadd2(x.a, y.a), __hadd2(x.b, y.b)};
}
__device__ __forceinline__ Four operator-(Four x, Four y) {
  return {__hsub2(x.a, y.a), __hsub2(x.b, y.b)};
}
// k · x + y
__device__ __forceinline__ Four fma(float k, Four x, Four y) {
  const __half2 f = __float2half2_rn(k);
  return {__hfma2(f, x.a, y.a), __hfma2(f, x.b, y.b)};
}
__device__ __forceinline__ __half2 tanh2(__half2 v) {
  std::uint32_t r;
  asm("tanh.approx.f16x2 %0, %1;" : "=r"(r) : "r"(as_word(v)));
  return as_half2(r);
}
// (v + skip) · tanh(sum), by pairs of halves
__device__ __forceinline__ std::uint32_t close(std::uint32_t v, std::uint32_t skip, std::uint32_t sum) {
  return as_word(__hmul2(__hadd2(as_half2(v), as_half2(skip)), tanh2(as_half2(sum))));
}
// The rows of a cell at the points 0, ±kA, ±kB and infinity, its columns at 0, ±1 and infinity. Their squares
// and the products of the transforms are exact in f16.
inline constexpr float kA = .75F, kB = 1.5F, kA2 = kA * kA, kB2 = kB * kB;
// The 24 points of nine taps (rows, then columns). In f32: with f16 steps the image would lose 0.6 to 2 dB.
__device__ __forceinline__ void weight_points(const float (&w)[9], float (&to)[kPoints]) {
#pragma unroll
  for (int x = 0; x < kPx; ++x) {
    float v[3];
#pragma unroll
    for (int r = 0; r < 3; ++r)
      v[r] = x == 0   ? w[3 * r]
             : x == 3 ? w[3 * r + 2]
                      : w[3 * r] + w[3 * r + 2] + (x == 1 ? w[3 * r + 1] : -w[3 * r + 1]);
    const float g = x == 1 || x == 2 ? .5F : 1.F;
    const float a = g / (2.F * kA2 * (kA2 - kB2)), b = g / (2.F * kB2 * (kB2 - kA2));
    const float at_a = fmaf(kA2, v[2], v[0]) * a, at_b = fmaf(kB2, v[2], v[0]) * b;
    to[x] = v[0] * (g / (kA2 * kB2));
    to[kPx + x] = fmaf(kA * a, v[1], at_a);
    to[2 * kPx + x] = fmaf(-kA * a, v[1], at_a);
    to[3 * kPx + x] = fmaf(kB * b, v[1], at_b);
    to[4 * kPx + x] = fmaf(-kB * b, v[1], at_b);
    to[5 * kPx + x] = v[2] * g;
  }
}
// 16 bytes from global to shared memory in the background, through L1 (the columns two warps share are read
// once); zeros if !ok.
__device__ __forceinline__ void copy16(std::uint32_t to, const void* from, bool ok) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(to), "l"(from), "r"(ok ? 16 : 0)
               : "memory");
}

// --- Convolution ---

// The four steps of a warp in a stage: the tile that has just been multiplied leaves, its gate closes, the
// next one is called, then transformed. A plan gives, one digit per step, the product each step comes before:
// 1, 2, 3, or 4 after them all. The first four warps follow A, the other four B.
__host__ __device__ constexpr int step(int plan, int i) {
  return (i == 0 ? plan / 1000 : i == 1 ? plan / 100 : i == 2 ? plan / 10 : plan) % 10 - 1;
}

// A thread of the block, and what it keeps in registers from one tile to the next.
template <int C, bool Gate>
struct Worker {
  using S = Shape<C>;
  static constexpr int kPieces = S::kLine / 16;  // 16-byte pieces of a pixel
  // The gate's x waits in registers; at 64 channels, for want of them, in shared memory next to its pixels.
  static constexpr bool kHeld = C == 48;
  static constexpr int kBeside = 8;  // planes further

  const Params& p;
  unsigned char* const raw;
  const std::uint32_t base;
  const int tid, warp, lane;
  std::uint32_t b[kOwn][S::kInner][S::kOut][2];  // the weights of the three points of the warp
  uint2 beside[kHeld ? S::kInner : 1][2];

  __device__ __forceinline__ Worker(const Params& params, unsigned char* shared, int thread)
      : p(params), raw(shared), base(smem_u32(shared)), tid(thread), warp(thread >> 5), lane(thread & 31) {}

  // The tiles of the block, one column of the image after the other: their places and the biases go to shared
  // memory. Returns how many.
  __device__ __forceinline__ int begin() const {
    const int rows = (p.y1 - p.top + kHeight - 1) / kHeight;
    const Share mine = share((p.fw + kWidth - 1) / kWidth * rows);
    if (mine.count == 0) return 0;
    for (unsigned i = tid; i < mine.count; i += kThreads) {
      const unsigned column = (mine.first + i) / rows, row = mine.first + i - column * rows;
      *reinterpret_cast<int*>(raw + S::kPlaces + 4 * i) =
          (p.top + static_cast<int>(row) * kHeight) * 65536 + static_cast<int>(column) * kWidth;
    }
    if (tid < C) {
      const float bias = __ldg(p.bias + (Gate ? order(tid) : tid));
      *reinterpret_cast<__half*>(raw + S::kBias + 2 * tid) = __float2half_rn(bias);
      if constexpr (Gate)
        *reinterpret_cast<__half*>(raw + S::kBias + S::kLine + 2 * tid) = __float2half_rn(__ldg(p.b1 + tid));
    }
    __syncthreads();
    return static_cast<int>(mine.count);
  }
  __device__ __forceinline__ int2 where(int i) const {
    const int v = *reinterpret_cast<const int*>(raw + S::kPlaces + 4 * i);
    return make_int2(v & 0xffff, v >> 16);
  }
  __device__ __forceinline__ unsigned long pixel_at(Ring ring, int x, int y) const {
    return static_cast<unsigned long>(ring.at(y)) * static_cast<unsigned>(p.fw * S::kLine) +
           static_cast<unsigned>(x * S::kLine);
  }
  // The weights leave 63 registers of the 255 at 64 channels: what a step derives from its thread is computed
  // again in each step, from an identifier the compiler may not take out of the loop.
  __device__ __forceinline__ Self self() const {
    int id;
    asm volatile("mov.u32 %0, %1;" : "=r"(id) : "r"(tid));
    return Self{id >> 5, id & 31};
  }

  // --- Inputs: a warp has two neighbouring cells, a lane four channels of one of them ---
  // The six columns of six pixels a warp needs come in the background, into planes that their transform will
  // fill: columns 0, 1 and 3 in the first cell, 2, 4 and 5 in the second. Each store of the transform then
  // depends on every read of the line it replaces, and the warp needs no meeting point in between. A lane has
  // 16 bytes of a line: of the columns 0 to 3 for each row, of the columns 4 and 5 for every other row.
  __device__ __forceinline__ static std::uint32_t park(int warp, int c, int r) {
    const int second = c == 2 || c >= 4, j = c == 0 || c == 2 ? 0 : c == 1 || c == 4 ? 1 : 3;
    return static_cast<std::uint32_t>((2 * warp + second) * S::kLine + (r * kPx + j) * S::kPlane);
  }
  __device__ __forceinline__ void call(std::uint32_t v, int2 at) const {
    const Self me = self();
    const int piece = me.lane & 7, c0 = me.lane >> 3, c1 = 4 + (c0 & 1), r1 = me.lane >> 4;
    const int x0 = at.x + 4 * me.warp - 1;
    const auto within = [](int v, int end) { return static_cast<unsigned>(v) < static_cast<unsigned>(end); };
    const auto source = [&](int c, int r) {
      return p.in + pixel_at(p.in_ring, x0 + c, at.y - 1 + r) + 16 * piece;
    };
    const std::uint32_t to0 = v + park(me.warp, c0, 0) + (piece << 4);
    const std::uint32_t to1 = v + park(me.warp, c1, r1) + (piece << 4);
    // Zeros around the image. Most tiles do without the tests: 2 % of the plain kernel's time, none of the
    // gate's.
    const auto copies = [&](bool inside) {
      const bool ok0 = inside || within(x0 + c0, p.fw), ok1 = inside || within(x0 + c1, p.fw);
      const auto row = [&](int r) { return inside || within(at.y - 1 + r, p.fh); };
#pragma unroll
      for (int r = 0; r < kPy; ++r)
        copy16(to0 + static_cast<std::uint32_t>(r * kPx * S::kPlane), source(c0, r), ok0 && row(r));
#pragma unroll
      for (int r = 0; r < kPy; r += 2)
        copy16(to1 + static_cast<std::uint32_t>(r * kPx * S::kPlane), source(c1, r + r1), ok1 && row(r + r1));
    };
    if (C == 64 || piece < kPieces) {
      if (!Gate && at.x > 0 && at.x + kWidth < p.fw && at.y > 0 && at.y + kHeight < p.fh)
        copies(true);
      else
        copies(false);
    }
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
      const std::uint32_t own_raw = v + park(me.warp, c + 2 * second, 0) + (u << 3);
#pragma unroll
      for (int r = 0; r < kPy; ++r) e[r] = lds64(own_raw + static_cast<std::uint32_t>(r * kPx * S::kPlane));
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

  // --- Weights: the points of the taps ---
  // The 24 points hold 2.7 times the bytes of the nine taps, and every SM reads them at every launch: the
  // taps alone come from L2, while the first tile does. A step of 16 inputs is as large as a buffer: each
  // warp transforms its share of it, then takes its own points from what all the warps have left.
  __device__ __forceinline__ static void points(const uint4 (&taps)[S::kTapWords / 4], int k,
                                                __half2 (&made)[kPoints][2]) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float w[2][9], to[2][kPoints];
#pragma unroll
      for (int t = 0; t < 9; ++t) {
        const int word = (k * 9 + t) * 2 + i;
        const uint4& four = taps[word / 4];
        const float2 v = unpack_half2(word % 4 == 0   ? four.x
                                      : word % 4 == 1 ? four.y
                                      : word % 4 == 2 ? four.z
                                                      : four.w);
        w[0][t] = v.x;
        w[1][t] = v.y;
      }
      weight_points(w[0], to[0]);
      weight_points(w[1], to[1]);
#pragma unroll
      for (int j = 0; j < kPoints; ++j) made[j][i] = __floats2half2_rn(to[0][j], to[1][j]);
    }
  }
  // With the first tile, which goes to the first buffer.
  __device__ __forceinline__ void weights_and_first() {
    call(base, where(0));
    const bool maker = S::kOut == kWarps || warp < S::kOut;
    uint4 taps[S::kTapWords / 4];
    if (maker)
#pragma unroll
      for (int i = 0; i < S::kTapWords / 4; ++i) taps[i] = __ldg(p.w + i * S::kOut * 32 + tid);
    turn(base);
    const std::uint32_t spare = base + S::kBuffer;
#pragma unroll
    for (int k = 0; k < S::kInner; ++k) {
      __half2 made[kPoints][2];
      if (maker) points(taps, k, made);
      if (k > 0) __syncthreads();
      if (maker)
#pragma unroll
        for (int j = 0; j < kPoints; ++j)
          sts64(spare + static_cast<std::uint32_t>(j * S::kPlane + tid * 8), as_word(made[j][0]),
                as_word(made[j][1]));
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
    __syncthreads();
  }

  // --- Products: the points From to To of the warp's three, in place ---
  template <int From, int To>
  __device__ __forceinline__ void multiply(std::uint32_t v) const {
    const Self me = self();
    v += static_cast<std::uint32_t>(me.warp * kOwn * S::kPlane);
    std::uint32_t a[2][4];
    const auto fetch = [&](int i) {
      ldmatrix4(a[i & 1],
                v + static_cast<std::uint32_t>(S::in(me.lane & 15, 2 * (i % S::kInner) + (me.lane >> 4)) +
                                               i / S::kInner * S::kPlane));
    };
    fetch(From * S::kInner);
#pragma unroll
    for (int q = From; q < To; ++q) {
      Frag<Acc::kF16> acc[S::kOut];
#pragma unroll
      for (int nt = 0; nt < S::kOut; ++nt) acc[nt].clear();
#pragma unroll
      for (int k = 0; k < S::kInner; ++k) {
        const int i = q * S::kInner + k;
        if (i + 1 < To * S::kInner) fetch(i + 1);
#pragma unroll
        for (int nt = 0; nt < S::kOut; ++nt) acc[nt].mma(a[i & 1], b[q][k][nt][0], b[q][k][nt][1]);
      }
#pragma unroll
      for (int np = 0; np < S::kOut / 2; ++np) {
        const std::uint32_t to =
            v + static_cast<std::uint32_t>(S::out(me.lane >> 2, np) + (me.lane & 3) * 8 + q * S::kPlane);
        sts64(to, acc[2 * np].r[0], acc[2 * np + 1].r[0]);
        sts64(to + 8 * S::kLine, acc[2 * np].r[1], acc[2 * np + 1].r[1]);
      }
    }
  }

  // --- Outputs ---
  // The eight pixels of the lane's cell from its 24 points: o[2 · row + column].
  __device__ __forceinline__ void turn_back(Four (&o)[kCellH * kCellW], std::uint32_t m, Self me) const {
    const int u = me.lane & 15;
    m += static_cast<std::uint32_t>(S::out(2 * me.warp + (me.lane >> 4), u >> 2) + ((u & 3) << 3));
    const Four bias = lds64(base + S::kBias + static_cast<std::uint32_t>(u << 3));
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
  __device__ __forceinline__ void rectify(std::uint32_t m, int2 at) const {
    const Self me = self();
    const int u = me.lane & 15;
    if (C != 64 && u >= C / 4) return;
    Four o[kCellH * kCellW];
    turn_back(o, m, me);
    const int x = at.x + 4 * me.warp + 2 * (me.lane >> 4);
    const __half2 zero = __float2half2_rn(0.F);
#pragma unroll
    for (Four& v : o) v = {__hmax2(v.a, zero), __hmax2(v.b, zero)};
    const auto store = [&](bool whole) {
#pragma unroll
      for (int k = 0; k < kCellH; ++k) {
        char* const to = p.out + pixel_at(p.out_ring, x, at.y + k) + 8 * u;
        const bool written = whole || (at.y + k >= p.y0 && at.y + k < p.y1);
#pragma unroll
        for (int c = 0; c < kCellW; ++c)
          if (written && (whole || x + c < p.fw))
            *reinterpret_cast<uint2*>(to + c * S::kLine) =
                make_uint2(as_word(o[2 * k + c].a), as_word(o[2 * k + c].b));
      }
    };
    if (at.y >= p.y0 && at.y + kHeight <= p.y1 && at.x + kWidth <= p.fw)
      store(true);
    else
      store(false);
  }
  // The end of a block of SPAN: (v + x) · tanh(W1 · v + b1), in two steps. The sixteen pixels v of the warp
  // first go back through its own lines, and x comes in the background.
  __device__ __forceinline__ void leave(std::uint32_t m, int2 at) {
    const Self me = self();
    if constexpr (kHeld) {
      const int g = me.lane >> 2, x = at.x + 4 * me.warp + (g & 1), y = at.y + (g >> 1);
      const char* const from = p.skip + pixel_at(p.skip_ring, x, y) + 8 * (me.lane & 3);
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int np = 0; np < S::kInner; ++np)
          beside[np][h] = x + 2 * h < p.fw && y >= p.y0 && y < p.y1
                              ? __ldg(reinterpret_cast<const uint2*>(from + 32 * np + 2 * h * S::kLine))
                              : make_uint2(0U, 0U);
    }
    const int u = me.lane & 15;
    const bool live = C == 64 || u < C / 4;
    Four o[kCellH * kCellW];
    if (live) turn_back(o, m, me);
    __syncwarp();
    m += static_cast<std::uint32_t>(2 * me.warp * S::kLine);
    if (live)
#pragma unroll
      for (int i = 0; i < kCellH * kCellW; ++i)
        sts64(m + S::pixel(i, kPieces * (me.lane >> 4) + (u >> 1)) + static_cast<std::uint32_t>((u & 1) << 3),
              o[i]);
    if constexpr (!kHeld) {
      __syncwarp();
#pragma unroll
      for (int k = 0; k < kPieces / 2; ++k) {
        const int rank = 32 * k + me.lane, i = rank / kPieces, piece = rank % kPieces;
        const int x = at.x + 4 * me.warp + 2 * (i >> 3) + (i & 1), y = at.y + (i >> 1 & 3);
        copy16(
            m + S::pixel(i & 7, kPieces * (i >> 3) + piece) + static_cast<std::uint32_t>(kBeside * S::kPlane),
            p.skip + pixel_at(p.skip_ring, x, y) + 16 * piece, x < p.fw && y >= p.y0 && y < p.y1);
      }
      ptx::cp_async_commit();
    }
  }
  __device__ __forceinline__ void gate(std::uint32_t m, int2 at) const {
    const Self me = self();
    const int lane = me.lane, g = lane >> 2, t = lane & 3;
    m += static_cast<std::uint32_t>(2 * me.warp * S::kLine);
    __syncwarp();
    std::uint32_t a[S::kInner][4];
#pragma unroll
    for (int k = 0; k < S::kInner; ++k)
      ldmatrix4(a[k], m + S::pixel(lane & 7, kPieces * (lane >> 3 & 1) + 2 * k + (lane >> 4)));
    // All the outputs advance together: the weights of an input step come while the products of the step
    // before are under way.
    const auto weights = [&](int k, int np) { return __ldg(p.w1 + (k * S::kInner + np) * 32 + lane); };
    Frag<Acc::kF16> d[S::kInner][2];
    uint4 w[S::kInner];
#pragma unroll
    for (int np = 0; np < S::kInner; ++np) {
      const uint2 b1 = lds64_words(base + S::kBias + S::kLine + static_cast<std::uint32_t>(32 * np + 8 * t));
      d[np][0].r[0] = d[np][0].r[1] = b1.x;
      d[np][1].r[0] = d[np][1].r[1] = b1.y;
      w[np] = weights(0, np);
    }
#pragma unroll
    for (int k = 0; k < S::kInner; ++k)
#pragma unroll
      for (int np = 0; np < S::kInner; ++np) {
        d[np][0].mma(a[k], w[np].x, w[np].y);
        d[np][1].mma(a[k], w[np].z, w[np].w);
        if (k + 1 < S::kInner) w[np] = weights(k + 1, np);
      }
    if constexpr (!kHeld) {
      ptx::cp_async_wait<0>();
      __syncwarp();
    }
    const int x = at.x + 4 * me.warp + (g & 1), y = at.y + (g >> 1);
    char* const to = p.out + pixel_at(p.out_ring, x, y) + 8 * t;
    // The stores alone are conditional: branches around the whole computation would keep the pairs apart.
    uint2 done[S::kInner][2];
#pragma unroll
    for (int np = 0; np < S::kInner; ++np)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint2 skip;
        if constexpr (kHeld)
          skip = beside[np][h];
        else
          skip = lds64_words(m + S::pixel(g, kPieces * h + 2 * np + (t >> 1)) +
                             static_cast<std::uint32_t>(kBeside * S::kPlane + ((t & 1) << 3)));
        done[np][h] =
            make_uint2(close(a[np][h], skip.x, d[np][0].r[h]), close(a[np][2 + h], skip.y, d[np][1].r[h]));
      }
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (x + 2 * h < p.fw && y >= p.y0 && y < p.y1)
#pragma unroll
        for (int np = 0; np < S::kInner; ++np)
          *reinterpret_cast<uint2*>(to + 32 * np + 2 * h * S::kLine) = done[np][h];
  }

  // --- Stages ---
  // Stage s of n + 1: tile s − 1 is multiplied, tile s − 2 leaves the other buffer and tile s enters it.
  template <int Plan>
  __device__ __forceinline__ void stage(int s, int n) {
    const std::uint32_t mine = base + static_cast<std::uint32_t>((s & 1) * S::kBuffer);
    const std::uint32_t other = base + static_cast<std::uint32_t>(((s & 1) ^ 1) * S::kBuffer);
    const bool busy = s >= 1 && s <= n;
    constexpr int out = step(Plan, 0), end = step(Plan, 1), in = step(Plan, 2), over = step(Plan, 3);
    const auto steps = [&](int i) {
      if (i == out && s >= 2) {
        if constexpr (Gate)
          leave(mine, where(s - 2));
        else
          rectify(mine, where(s - 2));
      }
      if constexpr (Gate)
        if (i == end && s >= 2) gate(mine, where(s - 2));
      if (i == in && s < n) call(mine, where(s));
      if (i == over && s < n) turn(mine);
    };
    constexpr auto stop = [](int i) { return i == out || (Gate && i == end) || i == in || i == over; };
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

template <int C, bool Gate, int A, int B>
__global__ void __launch_bounds__(kThreads, 1) convolution(Params p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800  // sm_75 has neither cp.async nor the shared memory
  extern __shared__ __align__(128) unsigned char raw[];
  Worker<C, Gate> worker(p, raw, static_cast<int>(threadIdx.x));
  const int n = worker.begin();
  if (n == 0) return;
  worker.weights_and_first();
#pragma unroll 1
  for (int s = 1; s < n + 2; ++s) {
    if (worker.warp < kWarps / 2)
      worker.template stage<A>(s, n);
    else
      worker.template stage<B>(s, n);
    __syncthreads();
  }
#endif
}

// The plans measured best on an AD104, among all of them.
inline constexpr int kPlans[2][2][2]{{{1113, 3334}, {1113, 3334}}, {{1113, 2234}, {1144, 2222}}};
template <int C, bool Gate>
inline constexpr auto kConvolution = convolution<C, Gate, kPlans[Gate][C == 64][0], kPlans[Gate][C == 64][1]>;

// --- Weights ---

// The 3×3 weights [output][tap][input] as the lanes take them: the four inputs of a B fragment, for the steps
// of 16 inputs, then the nine taps, one after the other in fours of words.
template <int C, bool Gate>
inline std::vector<std::uint32_t> pack(const std::uint16_t* w) {
  using S = Shape<C>;
  std::vector<std::uint32_t> out(static_cast<std::size_t>(S::kTapWords) * S::kOut * 32);
  for (int tid = 0; tid < S::kOut * 32; ++tid) {
    const int o = tid / 32 * 8 + tid % 32 / 4, channel = Gate ? order(order(o)) : order(o);
    for (int k = 0; k < S::kInner; ++k)
      for (int t = 0; t < 9; ++t)
        for (int i = 0; i < 2; ++i) {
          const std::uint16_t* const from = w + (channel * 9 + t) * C + 16 * k + tid % 4 * 2 + 8 * i;
          const int word = (k * 9 + t) * 2 + i;
          out[(word / 4 * S::kOut * 32 + tid) * 4 + word % 4] = from[0] | static_cast<std::uint32_t>(from[1])
                                                                              << 16U;
        }
  }
  return out;
}

// The gate's 1×1 [output][input], its inputs in the order the convolution leaves them in.
template <int C>
inline std::vector<std::uint32_t> pack_gate(const std::uint16_t* w) {
  std::vector<std::uint16_t> turned(static_cast<std::size_t>(C) * C);
  for (int o = 0; o < C; ++o)
    for (int i = 0; i < C; ++i) turned[o * C + i] = w[order(o) * C + order(i)];
  return span_native::pack(turned.data(), C, 1, C);
}

}  // namespace kirari::gpu::cuda::span_native::resident
