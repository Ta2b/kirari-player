// The 3×3 of SPAN's blocks on an RTX 20 (nets/span/turing.cu; docs/cuda-kernels.md, "SPAN on an RTX 20"): a
// 3×3 with its ReLU, and the end of a block, its third 3×3 with (v + x) · tanh(W1 · v + b1).
//
// F(4,3) across, the three rows of taps as they are: half of the products of the direct 3×3. The transform of
// the rows as well, which the RTX 30 and later use (nets/span/resident.cuh), would save another quarter of
// them, but its weights and its tiles do not fit in the 64 KB of shared memory a block has here.
//
// One block per SM, whose warps are of two kinds. The products: each warp keeps in its registers, for the
// whole launch, the weights of one point across for 32 of the outputs, and does nothing but multiply. The
// moves: from the lines of a tensor (nets/span/lines.h) to the six points of its cells in shared memory, and
// back from the sums. Three buffers of a tile take turns: the next tile comes into the one whose sums leave,
// the products read the second one and write the third. A tile is 32 × 3 pixels: with three rows of taps, the
// sums in progress come back to the same registers at each tile.

#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <vector>

#include "gpu/nvidia/kernels/conv/resident.cuh"
#include "gpu/nvidia/nets/span/lines.h"
#include "gpu/nvidia/nets/span/shares.h"

namespace kirari::gpu::cuda::span_native::turing {

using cuda::resident::as_half2;
using cuda::resident::as_word;
using span_lines::kCells;
using span_lines::kLine;
using span_lines::kSpan;

// --- Geometry ---

inline constexpr int kRows = 3;    // of a tile, and of taps
inline constexpr int kPoints = 6;  // of a cell of four pixels: 0, ±kA, ±kB and infinity
inline constexpr int kUnits = 2;   // of sixteen outputs in a warp that multiplies
inline constexpr float kA = .75F, kB = 1.5F, kA2 = kA * kA, kB2 = kB * kB;

template <int C>
struct Shape {
  static constexpr int kGroups = C / 8;                        // of eight channels: the k steps of a product
  static constexpr int kBlock = span_lines::block_bytes(C);    // of the 32 pixels of a row
  static constexpr int kWords = kRows * kGroups * kUnits * 2;  // of weights in a lane
  static constexpr int kMultipliers = kPoints * (C / 16) / kUnits;  // warps

  // Shared memory: the three buffers, a plane of eight lines for each point of each row; then what a launch
  // keeps there, W1 by planes too, and the biases of the 3×3 and of the 1×1.
  static constexpr int kPlane = kCells * kLine, kRow = kPoints * kPlane, kBuffer = kRows * kRow;
  static constexpr int kGate = 3 * kBuffer, kBias = kGate + kGroups * kPlane, kGateBias = kBias + kLine;
  static constexpr int kShared = kGateBias + kLine;

  // The unit u of a warp that multiplies: a point, and sixteen of the outputs. With 64 channels, the two
  // units of a warp have the same point and read the same planes.
  static constexpr bool kOnePoint = C == 64;
  struct Unit {
    int point, outputs;
  };
  __host__ __device__ static constexpr Unit unit(int warp, int u) {
    if (kOnePoint) return {warp % kPoints, warp / kPoints * 2 + u};
    return warp < kPoints ? Unit{warp, u} : Unit{(warp - kPoints) * 2 + u, 2};
  }
  // Where a plane keeps the group g of eight channels of its line: the eight lines an ldmatrix reads are on
  // distinct banks, and an exclusive or goes from a group to another one.
  __host__ __device__ static constexpr int piece(int line, int g) { return line * kLine + ((g ^ line) << 4); }
};

// The warps of a block. Those that move share the groups of channels of a 3×3; at the end of a block, there
// is one for each row of the gate, and one that brings the tiles in.
template <int C, bool Gate>
struct Team {
  static constexpr int kMultipliers = Shape<C>::kMultipliers, kMovers = Gate ? kRows + 1 : C / 16;
  static constexpr int kWarps = kMultipliers + kMovers, kThreads = kWarps * 32;
  // Those of a barrier, on both sides.
  static constexpr int kTile = kMultipliers + (Gate ? 1 : kMovers),
                       kSums = kMultipliers + (Gate ? kRows : kMovers);
  static constexpr int kRoom = kMovers;
};

struct Params {
  const char* in = nullptr;    // tensors by lines
  const char* skip = nullptr;  // the gate's x; may be out: a line is read before it is written
  char* out = nullptr;
  const uint4* w = nullptr;      // pack
  const uint4* fixed = nullptr;  // pack_fixed
  int fh = 0, fw = 0;
  unsigned row = 0;  // bytes of a row of a tensor
  span_lines::Shares shares;
  // From the last tile to the first one, with the taps in that order (pack): a layer that goes back over the
  // way of the one before finds what it wrote last in the L2.
  bool back = false;

  // From a row of a tile to the next one.
  __device__ __forceinline__ std::uint32_t step() const { return back ? 0U - row : row; }
};

// --- The rows of a block ---

// The rows y0 to y1 of a strip take the rows y0 - 1 to y1 in, three at a time; a tile completes the rows from
// the one above it to the one before its last. A launch that goes back up does the same from below.
struct Work {
  span_lines::Run run;
  int tiles;
};
__device__ __forceinline__ Work work(const Params& p) {
  const span_lines::Run run = run_of(p.shares, static_cast<int>(blockIdx.x));
  return {run, tiles_of(p.shares, run, kRows)};
}

// A tile: the byte of its first row, from the start of a tensor, and which pixels of the three rows it
// completes are to be written: up to the column `last`, for the rows of `kept`.
struct Tile {
  std::uint32_t at, last, kept;
};
template <int C>
class Walk {
 public:
  __device__ __forceinline__ Walk(const Params& p, const Work& all)
      : p_(p), strip_(all.run.strip), left_(all.run.left) {
    const int end = all.run.first + left_, below = end - p.fh, each = p.fh - p.shares.top;
    if (p.back && below > 0) {
      const int whole = (below - 1) / each;
      strip_ += (1 + whole) * p.shares.step;
      piece(p.shares.top, p.shares.top + below - whole * each);
    } else {
      piece(all.run.first, min(p.fh, end));
    }
  }

  // A tile that writes nothing, inside the image: before the first one, and after the last one.
  __device__ __forceinline__ Tile none() const { return {span_lines::kAbove * p_.row, 0U, 0U}; }
  __device__ __forceinline__ Tile next() {
    if (left_ <= 0) return none();
    const int down = p_.back ? -1 : 1;
    std::uint32_t kept = 0;
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const int y = y_ + down * (r - 1);
      if (y >= y0_ && y < y1_) kept |= 1U << r;
    }
    const Tile tile{static_cast<std::uint32_t>(y_ + span_lines::kAbove) * p_.row +
                        static_cast<std::uint32_t>(strip_ * Shape<C>::kBlock),
                    static_cast<std::uint32_t>(min(p_.fw - strip_ * kSpan, kSpan) - 1), kept};
    y_ += down * kRows;
    if (p_.back ? y_ < y0_ - 1 : y_ > y1_) {
      left_ -= y1_ - y0_;
      strip_ += down * p_.shares.step;
      if (p_.back)
        piece(max(p_.shares.top, p_.fh - left_), p_.fh);
      else
        piece(p_.shares.top, min(p_.fh, p_.shares.top + left_));
    }
    return tile;
  }

 private:
  // The rows y0 to y1 of the strip.
  __device__ __forceinline__ void piece(int y0, int y1) {
    y0_ = y0;
    y1_ = y1;
    y_ = p_.back ? y1 : y0 - 1;
  }

  const Params& p_;
  int strip_, left_;
  int y0_, y1_, y_;
};

__device__ __forceinline__ std::uint32_t lds32(std::uint32_t at) {
  std::uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(at));
  return v;
}
__device__ __forceinline__ void sts32(std::uint32_t at, std::uint32_t v) {
  asm volatile("st.shared.u32 [%0], %1;" ::"r"(at), "r"(v) : "memory");
}
// The next of the three buffers.
template <int C>
__device__ __forceinline__ void turn(std::uint32_t& at) {
  constexpr int kBuffer = Shape<C>::kBuffer;
  at = at >= 2 * kBuffer ? at - 2 * kBuffer : at + kBuffer;
}

// --- Barriers ---

// What one kind of warps waits for: the tile to multiply, the sums to take out, the room that they leave. The
// others say when it is there and go on, without waiting at that barrier: the producer and the consumer of
// the PTX ISA (barrier.arrive, barrier.sync). __syncthreads() is for a block that waits as a whole, at one
// place of the code.
enum class Need : int { kTile = 1, kSums = 2, kRoom = 3 };
template <Need N, int Warps>
__device__ __forceinline__ void ready() {
  asm volatile("bar.arrive %0, %1;" ::"n"(static_cast<int>(N)), "n"(Warps * 32) : "memory");
}
template <Need N, int Warps>
__device__ __forceinline__ void wait_for() {
  asm volatile("bar.sync %0, %1;" ::"n"(static_cast<int>(N)), "n"(Warps * 32) : "memory");
}

// --- Products ---

template <int C, bool Gate>
__device__ __forceinline__ void multiply(const Params& p, int warp, int lane, int tiles) {
  using S = Shape<C>;
  constexpr int kReads = S::kOnePoint ? 1 : kUnits;
  std::uint32_t w[kRows][S::kGroups][kUnits][2];
#pragma unroll
  for (int i = 0; i < S::kWords / 4; ++i)
    reinterpret_cast<uint4*>(w)[i] = __ldg(p.w + (i * S::kMultipliers + warp) * 32 + lane);

  // The planes are read where the first tile came in, and the sums written in the buffer before it.
  std::uint32_t from[kReads], to[kUnits];
#pragma unroll
  for (int u = 0; u < kUnits; ++u) {
    const typename S::Unit unit = S::unit(warp, u);
    const int plane = unit.point * S::kPlane;
    if (u < kReads) from[u] = static_cast<std::uint32_t>(plane + S::piece(lane & 7, lane >> 3));
    // Two outputs of two cells: the rows and the columns of a lane in the sums.
    to[u] = static_cast<std::uint32_t>(2 * S::kBuffer + plane +
                                       S::piece(2 * (lane & 3), 2 * unit.outputs + (lane >> 4)) +
                                       (lane >> 2 & 3) * 4);
  }
  std::uint32_t sum[kRows][kUnits][2] = {};

  using T = Team<C, Gate>;
#pragma unroll 1
  for (int s = 0; s < tiles; ++s) {
    wait_for<Need::kTile, T::kTile>();
    ready<Need::kSums, T::kSums>();  // those of the tile before
    std::uint32_t x[kReads][2][4];
    const auto load = [&](int row, int half) {
#pragma unroll
      for (int u = 0; u < kReads; ++u)
        ptx::ldmatrix4(x[u][half], (from[u] ^ static_cast<std::uint32_t>(half * 0x40)) +
                                       static_cast<std::uint32_t>(row * S::kRow));
    };
    load(0, 0);
#pragma unroll
    for (int row = 0; row < kRows; ++row) {
      // The taps of the row t reach the row above (2), the same one (1) and the one below (0), whose sums
      // begin.
#pragma unroll
      for (int u = 0; u < kUnits; ++u) sum[(row + 1) % kRows][u][0] = sum[(row + 1) % kRows][u][1] = 0U;
#pragma unroll
      for (int k = 0; k < S::kGroups; ++k) {
        if (k == 1) load(row, 1);
        if (k == 4 && row + 1 < kRows) load(row + 1, 0);
#pragma unroll
        for (int u = 0; u < kUnits; ++u)
#pragma unroll
          for (int t = 0; t < kRows; ++t)
            ptx::mma_f16(sum[(row + 1 - t + kRows) % kRows][u], w[t][k][u], x[u % kReads][k >> 2][k & 3]);
      }
#pragma unroll
      for (int u = 0; u < kUnits; ++u) {
        const std::uint32_t (&done)[2] = sum[(row + 2) % kRows][u];
        const std::uint32_t at = to[u] + static_cast<std::uint32_t>(row * S::kRow);
        sts32(at, __byte_perm(done[0], done[1], 0x5410));
        sts32(at ^ static_cast<std::uint32_t>(kLine | 0x10), __byte_perm(done[0], done[1], 0x7632));
      }
    }
#pragma unroll
    for (int u = 0; u < kReads; ++u) turn<C>(from[u]);
#pragma unroll
    for (int u = 0; u < kUnits; ++u) turn<C>(to[u]);
  }
  wait_for<Need::kTile, T::kTile>();
  ready<Need::kSums, T::kSums>();
}

// --- Transforms ---

__device__ __forceinline__ __half2 fma2(float k, __half2 x, __half2 y) {
  return __hfma2(__float2half2_rn(k), x, y);
}

// The six points of a cell from its pixels, the first one on its left and the last one on its right: twelve
// operations.
__device__ __forceinline__ void to_points(__half2 (&e)[kPoints]) {
  const __half2 v0 = fma2(-kB2, e[2], e[4]), v1 = fma2(-kB2, e[1], e[3]);
  const __half2 v2 = fma2(-kA2, e[2], e[4]), v3 = fma2(-kA2, e[1], e[3]);
  e[0] = fma2(kA2 * kB2, e[0], fma2(-kA2, e[2], v0));
  e[5] = fma2(kA2 * kB2, e[1], fma2(-kA2 - kB2, e[3], e[5]));
  e[1] = fma2(kA, v1, v0);
  e[2] = fma2(-kA, v1, v0);
  e[3] = fma2(kB, v3, v2);
  e[4] = fma2(-kB, v3, v2);
}
// The four pixels of a cell from its sums, with the bias: fourteen operations.
__device__ __forceinline__ void to_pixels(const __half2 (&m)[kPoints], __half2 bias, __half2 (&v)[4]) {
  const __half2 s0 = __hadd2(m[1], m[2]), s1 = __hsub2(m[1], m[2]);
  const __half2 s2 = __hadd2(m[3], m[4]), s3 = __hsub2(m[3], m[4]);
  v[0] = __hadd2(__hadd2(__hadd2(m[0], bias), s0), s2);
  v[1] = fma2(kB, s3, fma2(kA, s1, bias));
  v[2] = fma2(kB2, s2, fma2(kA2, s0, bias));
  v[3] = fma2(kB * kB2, s3, fma2(kA * kA2, s1, __hadd2(m[5], bias)));
}

__device__ __forceinline__ __half2 tanh2(__half2 v) {
  std::uint32_t r;
  asm("tanh.approx.f16x2 %0, %1;" : "=r"(r) : "r"(as_word(v)));
  return as_half2(r);
}
// max(v, 0): these cards have no maximum in halves.
__device__ __forceinline__ __half2 relu2(__half2 v) {
  std::uint32_t negative;
  asm("prmt.b32 %0, %1, %1, 0xbb99;" : "=r"(negative) : "r"(as_word(v)));  // the sign bits, spread
  return as_half2(as_word(v) & ~negative);
}

// --- Moves ---

// The lane of a warp that moves: a cell of each line it loads, and two channels of each group.
template <int C>
struct Mover {
  using S = Shape<C>;
  const int lane, cell = lane >> 2;
  // From the lane's bytes in the lines of the pixels 3 and 0 of a cell to those of the pixels on its left and
  // on its right: of the cells next to it, those at both ends being in the blocks next to this one.
  const int left = 3 * kLine + (cell > 0 ? -16 : 112 - S::kBlock);
  const int right = cell < kCells - 1 ? 16 : S::kBlock - 112;
  std::uint32_t own;  // its bytes in the planes of the buffer that is in turn, group 0

  __device__ __forceinline__ explicit Mover(int l)
      : lane(l), own(static_cast<std::uint32_t>(S::piece(l >> 2, 0) + (l & 3) * 4)) {}

  __device__ __forceinline__ static __half2 load(const char* from) {
    return as_half2(__ldg(reinterpret_cast<const std::uint32_t*>(from)));
  }
  __device__ __forceinline__ std::uint32_t place(int row, int g, int point) const {
    return (own ^ static_cast<std::uint32_t>(g << 4)) +
           static_cast<std::uint32_t>(row * S::kRow + point * S::kPlane);
  }
  __device__ __forceinline__ __half2 bias(int at, int g) const {
    return as_half2(lds32(static_cast<std::uint32_t>(at + g * 16 + (lane & 3) * 4)));
  }

  // The group g of the row at from (the lane's bytes in the first line of the block).
  __device__ __forceinline__ void call(__half2 (&e)[kPoints], const char* from, int g) const {
    from += g * 4 * kLine;
    e[0] = load(from + left);
#pragma unroll
    for (int x = 0; x < 4; ++x) e[1 + x] = load(from + x * kLine);
    e[5] = load(from + right);
  }
  __device__ __forceinline__ void enter(__half2 (&e)[kPoints], int row, int g) const {
    to_points(e);
#pragma unroll
    for (int i = 0; i < kPoints; ++i) sts32(place(row, g, i), as_word(e[i]));
  }
  __device__ __forceinline__ void sums(__half2 (&m)[kPoints], int row, int g) const {
#pragma unroll
    for (int i = 0; i < kPoints; ++i) m[i] = as_half2(lds32(place(row, g, i)));
  }
  __device__ __forceinline__ void inside(bool (&ok)[4], const Tile& tile, int row) const {
#pragma unroll
    for (int x = 0; x < 4; ++x)
      ok[x] = (tile.kept >> row & 1U) != 0U && static_cast<std::uint32_t>(cell * 4 + x) <= tile.last;
  }
};

// A 3×3 and its ReLU: each warp has two groups of channels of the three rows.
template <int C>
__device__ __forceinline__ void move_plain(const Params& p, const Work& all, int warp, int lane) {
  using T = Team<C, false>;
  constexpr int kApart = T::kMovers;  // from a group to the other one
  Mover<C> me(lane);
  Walk<C> walk(p, all);
  const std::uint32_t near = static_cast<std::uint32_t>(warp * 4 * kLine + lane * 4);
  Tile leaving = walk.none(), between = leaving;
#pragma unroll 1
  for (int s = 0; s < all.tiles + 2; ++s) {
    const Tile coming = walk.next();
    __half2 e[kRows][2][kPoints];
#pragma unroll
    for (int row = 0; row < kRows; ++row)
#pragma unroll
      for (int i = 0; i < 2; ++i)
        me.call(e[row][i], p.in + (coming.at + static_cast<std::uint32_t>(row) * p.step() + near),
                i * kApart);
    if (s > 0) wait_for<Need::kSums, T::kSums>();
#pragma unroll
    for (int row = 0; row < kRows; ++row) {
      bool ok[4];
      me.inside(ok, leaving, row);
      // The rows a tile completes start one above it.
      char* const to = p.out + (leaving.at + static_cast<std::uint32_t>(row) * p.step() - p.step() + near);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int g = warp + i * kApart;
        __half2 m[kPoints], v[4];
        me.sums(m, row, g);
        to_pixels(m, me.bias(Shape<C>::kBias, g), v);
#pragma unroll
        for (int x = 0; x < 4; ++x)
          if (ok[x]) *reinterpret_cast<__half2*>(to + (i * kApart * 4 + x) * kLine) = relu2(v[x]);
        me.enter(e[row][i], row, g);
      }
    }
    if (s <= all.tiles) ready<Need::kTile, T::kTile>();
    turn<C>(me.own);
    leaving = between;
    between = coming;
  }
}

// The end of a block: a warp has all the channels of a row. The lines of v are the operand of the 1×1,
// sixteen pixels at a time, and its sums come out as they are.
template <int C>
__device__ __forceinline__ void move_gate(const Params& p, const Work& all, int row, int lane) {
  using S = Shape<C>;
  using T = Team<C, true>;
  constexpr int kTogether = 2;  // groups of outputs: four chains of sums, a product comes out after the next
  Mover<C> me(lane);
  Walk<C> walk(p, all);
  const std::uint32_t near =
      static_cast<std::uint32_t>(row) * p.step() + static_cast<std::uint32_t>(lane * 4);
  const auto w1 = static_cast<std::uint32_t>(S::kGate + S::piece(lane & 7, lane >> 3));
  Tile leaving = walk.none(), between = leaving;
#pragma unroll 1
  for (int s = 0; s < all.tiles + 2; ++s) {
    __half2 m[S::kGroups][kPoints], v[S::kGroups][4];
    if (s > 0) wait_for<Need::kSums, T::kSums>();
#pragma unroll
    for (int g = 0; g < S::kGroups; ++g) me.sums(m[g], row, g);
#pragma unroll
    for (int g = 0; g < S::kGroups; ++g) to_pixels(m[g], me.bias(S::kBias, g), v[g]);
    if (s <= all.tiles) ready<Need::kRoom, T::kRoom>();
    const Tile coming = walk.next();
    if (leaving.kept != 0U) {
      const std::uint32_t at = leaving.at + near - p.step();
      bool ok[4];
      me.inside(ok, leaving, row);
#pragma unroll
      for (int h = 0; h < S::kGroups; h += kTogether) {
        std::uint32_t w[kTogether][2][4], sum[kTogether][2][2];
        __half2 skip[kTogether][4];
#pragma unroll
        for (int o = 0; o < kTogether; ++o) {
          const std::uint32_t plane = w1 + static_cast<std::uint32_t>((h + o) * S::kPlane);
          ptx::ldmatrix4(w[o][0], plane);
          ptx::ldmatrix4(w[o][1], plane ^ 0x40U);
          const std::uint32_t bias = as_word(me.bias(S::kGateBias, h + o));
#pragma unroll
          for (int x = 0; x < 4; ++x) {
            sum[o][x >> 1][x & 1] = bias;
            skip[o][x] = me.load(p.skip + (at + static_cast<std::uint32_t>(((h + o) * 4 + x) * kLine)));
          }
        }
#pragma unroll
        for (int g = 0; g < S::kGroups; ++g)
#pragma unroll
          for (int o = 0; o < kTogether; ++o)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
              const std::uint32_t a[2] = {as_word(v[g][2 * i]), as_word(v[g][2 * i + 1])};
              ptx::mma_f16(sum[o][i], a, w[o][g >> 2][g & 3]);
            }
#pragma unroll
        for (int o = 0; o < kTogether; ++o)
#pragma unroll
          for (int x = 0; x < 4; ++x) {
            const std::uint32_t line = at + static_cast<std::uint32_t>(((h + o) * 4 + x) * kLine);
            const __half2 gate = tanh2(as_half2(sum[o][x >> 1][x & 1]));
            const __half2 done = __hmul2(__hadd2(v[h + o][x], skip[o][x]), gate);
            if (ok[x]) *reinterpret_cast<__half2*>(p.out + line) = done;
          }
      }
    }
    turn<C>(me.own);
    leaving = between;
    between = coming;
  }
}

// The next tile of a gate, once its sums have left the place.
template <int C>
__device__ __forceinline__ void move_in(const Params& p, const Work& all, int lane) {
  using T = Team<C, true>;
  constexpr int kAll = kRows * Shape<C>::kGroups, kAhead = 8;  // groups of a row; those on their way
  Mover<C> me(lane);
  Walk<C> walk(p, all);
#pragma unroll 1
  for (int s = 0; s <= all.tiles; ++s) {
    const std::uint32_t from = walk.next().at + static_cast<std::uint32_t>(lane * 4);
    const auto call = [&](__half2(&e)[kPoints], int i) {
      me.call(e, p.in + (from + static_cast<std::uint32_t>(i % kRows) * p.step()), i / kRows);
    };
    __half2 e[kAll][kPoints];
#pragma unroll
    for (int i = 0; i < kAhead; ++i) call(e[i], i);
    wait_for<Need::kRoom, T::kRoom>();
#pragma unroll
    for (int i = 0; i < kAll; ++i) {
      if (i + kAhead < kAll) call(e[i + kAhead], i + kAhead);
      me.enter(e[i], i % kRows, i / kRows);
    }
    ready<Need::kTile, T::kTile>();
    turn<C>(me.own);
  }
}

// --- Kernel ---

template <int C, bool Gate>
__global__ void __launch_bounds__(Team<C, Gate>::kThreads, 1) convolution(const Params p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
  using S = Shape<C>;
  extern __shared__ __align__(128) unsigned char raw[];
  const int thread = static_cast<int>(threadIdx.x), warp = thread >> 5, lane = thread & 31;
  constexpr int kFixed = (S::kShared - S::kGate) / 16, kFirst = Gate ? 0 : (S::kBias - S::kGate) / 16;
#pragma unroll 1
  for (int i = kFirst + thread; i < kFixed; i += Team<C, Gate>::kThreads)
    reinterpret_cast<uint4*>(raw + S::kGate)[i] = __ldg(p.fixed + i);
  __syncthreads();
  const Work all = work(p);
  // The products have the lowest warps: up to 4 % less time than after the moves.
  const int mover = warp - S::kMultipliers;
  if (mover < 0)
    multiply<C, Gate>(p, warp, lane, all.tiles);
  else if constexpr (!Gate)
    move_plain<C>(p, all, mover, lane);
  else if (mover == kRows)
    move_in<C>(p, all, lane);
  else
    move_gate<C>(p, all, mover, lane);
#endif
}

// --- Weights ---

// The weights [output][3×3][input] of a 3×3 at the six points across, for each row of taps, in the order of
// the lanes that keep them. back: for a launch that goes up.
template <int C>
std::vector<std::uint32_t> pack(const std::uint16_t* weights, bool back) {
  using S = Shape<C>;
  constexpr float a = 1.F / (2.F * kA2 * (kA2 - kB2)), b = 1.F / (2.F * kB2 * (kB2 - kA2));
  constexpr std::size_t kInputs = C, kOutputs = C;
  std::vector<std::uint16_t> points(kPoints * kRows * kOutputs * kInputs);
  const auto at = [&](int point, int row, int output) {
    return points.data() +
           ((static_cast<std::size_t>(point) * kRows + static_cast<std::size_t>(row)) * kOutputs +
            static_cast<std::size_t>(output)) *
               kInputs;
  };
  for (int o = 0; o < C; ++o)
    for (int t = 0; t < kRows; ++t)
      for (int i = 0; i < C; ++i) {
        float w[3];
        for (int c = 0; c < 3; ++c)
          w[c] = __half2float(__ushort_as_half(
              weights[static_cast<std::size_t>(o * 9 + 3 * (back ? kRows - 1 - t : t) + c) * C + i]));
        const float even_a = (kA2 * w[2] + w[0]) * a, even_b = (kB2 * w[2] + w[0]) * b;
        const float to[kPoints] = {w[0] / (kA2 * kB2),     kA * a * w[1] + even_a,  -kA * a * w[1] + even_a,
                                   kB * b * w[1] + even_b, -kB * b * w[1] + even_b, w[2]};
        for (int q = 0; q < kPoints; ++q) at(q, t, o)[i] = __half_as_ushort(__float2half_rn(to[q]));
      }
  constexpr int kLanes = S::kMultipliers * 32;
  std::vector<std::uint32_t> packed(static_cast<std::size_t>(S::kWords) * kLanes);
  for (int l = 0; l < kLanes; ++l)
    for (int word = 0; word < S::kWords; ++word) {
      const int row = word % 2, u = word / 2 % kUnits, k = word / (2 * kUnits) % S::kGroups;
      const int t = word / (2 * kUnits * S::kGroups), lane = l % 32;
      const typename S::Unit unit = S::unit(l / 32, u);
      // Of the sixteen rows of the mma, a lane has two, which are neighbours among the outputs.
      const std::uint16_t* const from = at(unit.point, t, unit.outputs * 16 + 2 * (lane / 4) + row);
      const int i = 8 * k + 2 * (lane % 4);
      packed[static_cast<std::size_t>(word / 4 * kLanes + l) * 4 + static_cast<std::size_t>(word % 4)] =
          from[i] | static_cast<std::uint32_t>(from[i + 1]) << 16U;
    }
  return packed;
}

// What a launch keeps in shared memory from kGate on: W1 [output][input], null without a gate, and the biases
// of the 3×3 and of the 1×1.
template <int C>
std::vector<std::uint32_t> pack_fixed(const float* bias, const std::uint16_t* w1, const float* gate_bias) {
  using S = Shape<C>;
  std::vector<std::uint32_t> fixed(static_cast<std::size_t>(S::kShared - S::kGate) / 4);
  const auto put = [&](int at, std::uint16_t v) {
    fixed[static_cast<std::size_t>(at) / 4] |= static_cast<std::uint32_t>(v) << (at % 4 * 8);
  };
  const auto half = [](float v) { return __half_as_ushort(__float2half_rn(v)); };
  for (int o = 0; o < C; ++o) {
    put(S::kBias - S::kGate + 2 * o, half(bias[o]));
    if (w1 == nullptr) continue;
    put(S::kGateBias - S::kGate + 2 * o, half(gate_bias[o]));
    for (int i = 0; i < C; ++i)
      put(o / 8 * S::kPlane + S::piece(o % 8, i / 8) + i % 8 * 2, w1[static_cast<std::size_t>(o) * C + i]);
  }
  return fixed;
}

}  // namespace kirari::gpu::cuda::span_native::turing
