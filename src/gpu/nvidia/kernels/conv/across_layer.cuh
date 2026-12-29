// The layers of 64 inputs and 64 outputs on an RTX 20, y = PReLU(more + conv(PReLU(x))), on tensors by pixels
// or by groups of eight channels (kernels/conv/units.cu): a 3×3 by F(4,3) across, a transposed 4×4 of stride
// 2 by F(5,2). Of the sixteen taps of the latter, an output only takes the four of its phase, the parity of
// its row and of its column: a phase is a 2×2 on the input, one or none down and to the right. Layers with
// more channels are several of these, a launch for each 64 inputs, blocks for each 64 outputs and each phase.
//
// One block per SM, whose warps are of three kinds. Twelve multiply: each keeps in its registers, for the
// whole launch, the weights of one point across for 32 of the outputs. Two bring the pixels to the six points
// of their cells in shared memory, two take the sums back to the pixels. Three buffers of a tile of eight
// cells and three rows take turns, as in nets/span/turing_block.cuh: here they move 16 bytes at a time.
//
// A line of 128 bytes holds eight pixels, four apart, or eight sums; its sixteen bytes of eight channels are
// swizzled by the line: a load or a store of a warp then finds its lines on distinct banks. On a T4, a store
// of eight lines on the same bank took 32 cycles instead of 5.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <vector>

#include "gpu/nvidia/kernels/conv/across.cuh"
#include "gpu/nvidia/kernels/conv/resident.cuh"
#include "gpu/nvidia/kernels/conv/strips.h"
#include "gpu/nvidia/kernels/ptx.cuh"

namespace kirari::gpu::cuda::conv_across {

using resident::as_half2;
using resident::as_word;

inline constexpr int kChannels = 64, kGroups = kChannels / 8, kCells = 8;

// Shared memory: three buffers of three rows, a plane for each of the six points.
inline constexpr int kLine = 128, kPlane = 8 * kLine, kRowBytes = kPoints * kPlane,
                     kBuffer = kRows * kRowBytes, kLayerBytes = 3 * kBuffer;
// Warps: those that multiply come first.
inline constexpr int kMultipliers = 12, kMovers = 2;  // of each kind
inline constexpr int kLayerThreads = (kMultipliers + 2 * kMovers) * 32;

// Taps: a side of the weights, 3 or 2 for a phase of a transposed 4×4.
template <int Taps>
struct Form {
  static_assert(Taps == 3 || Taps == 2);
  static constexpr int kWide = kPoints + 1 - Taps, kSpan = kCells * kWide;  // the pixels of a cell, of a tile
  static constexpr int kAround = Taps - 1;  // the rows a piece of a strip adds
  static constexpr int kPhases = Taps == 2 ? 4 : 1;
  static constexpr std::size_t kWords = std::size_t{Taps} * kGroups * kMultipliers * 32 * 4;
};

// A tensor: the bytes from a row, from a pixel and from eight channels to the next ones.
template <typename Byte>
struct Lattice {
  Byte* at = nullptr;
  unsigned row = 0, pixel = 0, group = 0;

  __device__ __forceinline__ Byte* of(int y, int x) const {
    return at + (static_cast<unsigned long>(y) * row + static_cast<unsigned long>(x) * pixel);
  }
};

struct LayerParams {
  Lattice<const char> in, more;
  Lattice<char> out;
  const uint4* w;     // pack_across, for each 64 outputs and each phase
  const uint4* bias;  // halves
  int height, width;
  __half2 in_slope, out_slope;
  strips::Shares shares;  // of the SMs that share 64 outputs of a phase
};

// The sixteen bytes of the group g of channels in a line of a plane.
__device__ __forceinline__ std::uint32_t piece(int line, int g) {
  return static_cast<std::uint32_t>(line * kLine + ((g ^ (line & 7)) << 4));
}
// The next of the three buffers.
__device__ __forceinline__ void turn(std::uint32_t& at) {
  at = at >= 2 * kBuffer ? at - 2 * kBuffer : at + kBuffer;
}

// --- The rows of a block ---

// A tile completes three rows from y: those of `kept` are written.
struct Tile {
  int x, y;
  unsigned kept;
};
// The rows y0 to y1 of a strip, three at a time, start with those whose sums lack the rows above.
template <int Taps>
class Walk {
 public:
  __device__ __forceinline__ Walk(const LayerParams& p, const strips::Run& run)
      : p_(p), strip_(run.strip), left_(run.left) {
    piece(run.first, min(p.height, run.first + left_));
  }
  // A tile that reads nothing and writes nothing, before the first one and after the last one.
  __device__ __forceinline__ static Tile none() { return {0, -8, 0U}; }
  __device__ __forceinline__ Tile next() {
    if (left_ <= 0) return none();
    Tile tile{strip_ * Form<Taps>::kSpan, y_, 0U};
#pragma unroll
    for (int r = 0; r < kRows; ++r)
      if (y_ + r >= y0_ && y_ + r < y1_) tile.kept |= 1U << r;
    y_ += kRows;
    if (y_ >= y1_) {
      left_ -= y1_ - y0_;
      strip_ += p_.shares.step;
      piece(p_.shares.top, min(p_.height, p_.shares.top + left_));
    }
    return tile;
  }

 private:
  __device__ __forceinline__ void piece(int y0, int y1) {
    y0_ = y0;
    y1_ = y1;
    y_ = y0 - Form<Taps>::kAround;
  }

  const LayerParams& p_;
  int strip_, left_, y0_, y1_, y_;
};

// --- Products ---

template <int Taps>
__device__ __forceinline__ void multiply(const LayerParams& p, int warp, int lane, int tiles) {
  std::uint32_t w[Taps][kGroups][2][2];
  const uint4* const weights = p.w + blockIdx.y * (Form<Taps>::kWords / 4) + warp * 32 + lane;
#pragma unroll
  for (int i = 0; i < Taps * kGroups; ++i)
    reinterpret_cast<uint4*>(w)[i] = __ldg(weights + i * kMultipliers * 32);

  // A warp has a point and 32 outputs: a lane, two pixels of two cells and, twice, two outputs. The planes
  // are read where the first tile came in, and the sums written in the buffer before it.
  const int plane = warp % kPoints * kPlane, outputs = warp / kPoints * 4;
  const int n = lane >> 2, cell = 2 * (lane & 3);
  std::uint32_t from = static_cast<std::uint32_t>(plane) + piece(lane & 7, lane >> 3);
  std::uint32_t to = static_cast<std::uint32_t>(2 * kBuffer + plane) + piece(cell, outputs + (n >> 1)) +
                     static_cast<std::uint32_t>((n & 1) * 8);
  std::uint32_t sum[kRows][2][2] = {};
#pragma unroll 1
  for (int s = 0; s < tiles; ++s) {
    wait_for<Need::kTile, kMultipliers + kMovers>();
    ready<Need::kSums, kMultipliers + kMovers>();  // those of the tile before
    std::uint32_t x[2][4];
    const auto load = [&](int row, int half) {
      ptx::ldmatrix4(x[half], (from ^ static_cast<std::uint32_t>(half * 64)) +
                                  static_cast<std::uint32_t>(row * kRowBytes));
    };
    load(0, 0);
#pragma unroll
    for (int row = 0; row < kRows; ++row) {
      // The last row of taps completes a row of the output, the first one begins another below it.
      constexpr int kLast = Taps - 1;
#pragma unroll
      for (int u = 0; u < 2; ++u) sum[(row + kLast) % kRows][u][0] = sum[(row + kLast) % kRows][u][1] = 0U;
#pragma unroll
      for (int k = 0; k < kGroups; ++k) {
        if (k == 1) load(row, 1);
        if (k == 4 && row + 1 < kRows) load(row + 1, 0);
#pragma unroll
        for (int u = 0; u < 2; ++u)
#pragma unroll
          for (int t = 0; t < Taps; ++t)
            ptx::mma_f16(sum[(row + kLast - t) % kRows][u], w[t][k][u], x[k >> 2][k & 3]);
      }
      // The sixteen outputs of a pixel are two mma: a lane writes four that follow one another.
      const auto& done = sum[row];
      const std::uint32_t at = to + static_cast<std::uint32_t>(row * kRowBytes);
      resident::sts64(at, __byte_perm(done[0][0], done[0][1], 0x5410),
                      __byte_perm(done[1][0], done[1][1], 0x5410));
      resident::sts64(at ^ static_cast<std::uint32_t>(kLine | 16),
                      __byte_perm(done[0][0], done[0][1], 0x7632),
                      __byte_perm(done[1][0], done[1][1], 0x7632));
    }
    turn(from);
    turn(to);
  }
  wait_for<Need::kTile, kMultipliers + kMovers>();
  ready<Need::kSums, kMultipliers + kMovers>();
}

// --- Moves ---

struct Eight {
  __half2 v[4];
};
// The phase of a block: how far down and to the right the pixels it reads go.
struct Phase {
  int down = 0, right = 0;
};
template <int Taps>
__device__ __forceinline__ Phase phase() {
  if constexpr (Taps == 3) return {};
  return {static_cast<int>(blockIdx.y >> 1 & 1), static_cast<int>(blockIdx.y & 1)};
}
__device__ __forceinline__ Eight eight(uint4 q) {
  return {{as_half2(q.x), as_half2(q.y), as_half2(q.z), as_half2(q.w)}};
}

// A lane that moves: eight channels of a cell, of each of the three rows.
struct Seat {
  int group, cell;
  std::uint32_t own;  // its bytes in the planes of the buffer that is in turn

  __device__ __forceinline__ Seat(int mover, int lane)
      : group(lane & 7), cell(4 * mover + (lane >> 3)), own(piece(cell, group)) {}
  __device__ __forceinline__ std::uint32_t place(int row, int point) const {
    return own + static_cast<std::uint32_t>(row * kRowBytes + point * kPlane);
  }
};

// kSlope: the input goes through its PReLU.
template <int Taps, bool kSlope>
__device__ __forceinline__ void enter(const LayerParams& p, const strips::Run& run, int tiles, Seat me) {
  Lattice<const char> in = p.in;
  in.at += static_cast<unsigned long>(me.group) * in.group;
  const Phase to = phase<Taps>();
  const int down = Taps - 2 + to.down, left = to.right - 1;  // of a row, of a pixel to what they read first
  Walk<Taps> walk(p, run);
#pragma unroll 1
  for (int s = 0; s <= tiles; ++s) {
    const Tile tile = walk.next();
    uint4 pixels[kRows][kPoints];
#pragma unroll
    for (int row = 0; row < kRows; ++row)
#pragma unroll
      for (int i = 0; i < kPoints; ++i) {
        const int y = tile.y + down + row, x = tile.x + Form<Taps>::kWide * me.cell + left + i;
        pixels[row][i] = make_uint4(0U, 0U, 0U, 0U);
        if (resident::within(y, p.height) && resident::within(x, p.width))
          pixels[row][i] = __ldg(reinterpret_cast<const uint4*>(in.of(y, x)));
      }
    wait_for<Need::kRoom, 2 * kMovers>();
#pragma unroll
    for (int row = 0; row < kRows; ++row) {
      __half2 e[4][kPoints];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
#pragma unroll
        for (int i = 0; i < kPoints; ++i) {
          e[c][i] = eight(pixels[row][i]).v[c];
          if constexpr (kSlope) e[c][i] = resident::rectified(e[c][i], p.in_slope);
        }
        to_points(e[c]);
      }
#pragma unroll
      for (int i = 0; i < kPoints; ++i)
        ptx::sts128(me.place(row, i),
                    make_uint4(as_word(e[0][i]), as_word(e[1][i]), as_word(e[2][i]), as_word(e[3][i])));
    }
    ready<Need::kTile, kMultipliers + kMovers>();
    turn(me.own);
  }
}

// The pixels of a cell in two of the eight channels, the pair c, from its sums and from what is added to
// them.
template <bool kMore, bool kSlope, int kWide>
__device__ __forceinline__ void finish(const LayerParams& p, const Eight (&sums)[kPoints], __half2 bias,
                                       const uint4 (&before)[kWide], int c, __half2 (&v)[kWide]) {
  __half2 m[kPoints];
#pragma unroll
  for (int i = 0; i < kPoints; ++i) m[i] = sums[i].v[c];
  to_pixels(m, bias, v);
#pragma unroll
  for (int i = 0; i < kWide; ++i) {
    if constexpr (kMore) v[i] = __hadd2(v[i], eight(before[i]).v[c]);
    if constexpr (kSlope) v[i] = resident::rectified(v[i], p.out_slope);
  }
}

// kMore: something is added; kSlope: the output goes through its PReLU.
template <int Taps, bool kMore, bool kSlope>
__device__ __forceinline__ void leave(const LayerParams& p, const strips::Run& run, int tiles, Seat me) {
  using F = Form<Taps>;
  const int group = static_cast<int>(blockIdx.y) / F::kPhases * kGroups + me.group;
  Lattice<const char> more = p.more;
  Lattice<char> out = p.out;
  more.at += static_cast<unsigned long>(group) * more.group;
  out.at += static_cast<unsigned long>(group) * out.group;
  if constexpr (F::kPhases == 4) {  // a row and a pixel out of two; what is added is there already
    const Phase to = phase<Taps>();
    out.at = out.of(to.down, to.right);
    out.row *= 2;
    out.pixel *= 2;
    more = {out.at, out.row, out.pixel, out.group};
  }
  // The launches that add to a transposed 4×4 are never its first one.
  const bool biased = !(kMore && F::kPhases == 4);
  const Eight bias = eight(biased ? __ldg(p.bias + group) : make_uint4(0U, 0U, 0U, 0U));
  Walk<Taps> walk(p, run);
  Tile tile = Walk<Taps>::none();  // for two turns: the tiles that enter are two ahead
#pragma unroll 1
  for (int s = 0; s < tiles + 2; ++s) {
    const int left = tile.x + F::kWide * me.cell;
    // Two ways to say the same: with either alone, one of the two shapes spills registers.
    const auto kept = [&](int row, int i) {
      return (tile.kept >> row & 1U) != 0U && (Taps == 3 ? left + i < p.width : i < p.width - left);
    };
    uint4 before[kRows][F::kWide];
    if constexpr (kMore)
#pragma unroll
      for (int row = 0; row < kRows; ++row)
#pragma unroll
        for (int i = 0; i < F::kWide; ++i)
          if (kept(row, i))
            before[row][i] = ptx::ldg128(reinterpret_cast<const uint4*>(more.of(tile.y + row, left + i)));
    if (s > 0) wait_for<Need::kSums, kMultipliers + kMovers>();
    // All the sums at once, for their place to be free sooner; the registers do not hold them with what is
    // added.
    Eight sums[kRows][kPoints];
    const auto take = [&](int row) {
#pragma unroll
      for (int i = 0; i < kPoints; ++i) sums[row][i] = eight(ptx::lds128(me.place(row, i)));
      if (row + 1 == kRows && s <= tiles) ready<Need::kRoom, 2 * kMovers>();
    };
    if constexpr (!kMore)
#pragma unroll
      for (int row = 0; row < kRows; ++row) take(row);
#pragma unroll
    for (int row = 0; row < kRows; ++row) {
      if constexpr (kMore) take(row);
      __half2 v[4][F::kWide];
#pragma unroll
      for (int c = 0; c < 4; ++c) finish<kMore, kSlope>(p, sums[row], bias.v[c], before[row], c, v[c]);
#pragma unroll
      for (int i = 0; i < F::kWide; ++i)
        if (kept(row, i))
          *reinterpret_cast<uint4*>(out.of(tile.y + row, left + i)) =
              make_uint4(as_word(v[0][i]), as_word(v[1][i]), as_word(v[2][i]), as_word(v[3][i]));
    }
    turn(me.own);
    if (s > 0) tile = walk.next();
  }
}

// --- Kernel ---

// Blocks: [64 outputs][phase][SM].
template <int Taps, bool kInSlope, bool kMore, bool kOutSlope>
__global__ void __launch_bounds__(kLayerThreads, 1) across_layer(const LayerParams p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
  extern __shared__ __align__(128) unsigned char raw[];
  static_cast<void>(raw);
  const int warp = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31);
  const strips::Run run = run_of(p.shares, static_cast<int>(blockIdx.x));
  const int tiles = tiles_of(p.shares, run, kRows, Form<Taps>::kAround), mover = warp - kMultipliers;
  if (mover < 0)
    multiply<Taps>(p, warp, lane, tiles);
  else if (mover < kMovers)
    enter<Taps, kInSlope>(p, run, tiles, Seat(mover, lane));
  else
    leave<Taps, kMore, kOutSlope>(p, run, tiles, Seat(mover - kMovers, lane));
#endif
}

// --- Weights ---

// The weights of(output, row, column, input) of 64 outputs by 64 inputs, at the six points, by the lanes that
// keep them.
template <int Taps, class Weight>
inline void pack_across(std::vector<std::uint32_t>& to, const Weight& of) {
  for (int k = 0; k < Taps * kGroups; ++k)
    for (int thread = 0; thread < kMultipliers * 32; ++thread)
      for (int word = 0; word < 4; ++word) {
        const int warp = thread / 32, lane = thread % 32;
        const int output = 32 * (warp / kPoints) + 4 * (lane / 4) + word;
        std::uint32_t halves = 0;
        for (int i = 0; i < 2; ++i) {
          const auto tap = [&](int x) {
            return of(output, k / kGroups, x, 8 * (k % kGroups) + 2 * (lane % 4) + i);
          };
          std::array<float, kPoints> points;
          if constexpr (Taps == 3)
            points = weights_at(tap(0), tap(1), tap(2));
          else
            points = weights_at(tap(0), tap(1));
          halves |= static_cast<std::uint32_t>(
                        __half_as_ushort(__float2half_rn(points[static_cast<std::size_t>(warp % kPoints)])))
                    << (16 * i);
        }
        to.push_back(halves);
      }
}

}  // namespace kirari::gpu::cuda::conv_across
