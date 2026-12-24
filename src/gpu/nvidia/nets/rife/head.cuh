// Sections: Parameters; Geometry; Block; Tables; End of the network; Weights.
//
// The kernel of the heads (nets/rife/head.h) at 64 inputs, whose outputs go to the tables, and at 32, whose
// outputs end the network: a transposed 4 × 4 of stride 2 by Winograd (Lavin and Gray, arXiv 1509.09308).
//
// The outputs of a same parity are a 2 × 2 convolution of the pixels. F(2, 2) on both sides: a cell of 3 × 3
// pixels gives two outputs of each parity each way, by nine products instead of sixteen.
//
// Twelve warps of a block only multiply: each keeps in registers the weights of a point of the rows, for one
// parity of the rows of outputs. Four others put the sums together and write the texels. All of them bring
// the pixels in, the multipliers between two steps. The warps wait for each other through counts in shared
// memory (kernels/count.cuh).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <type_traits>
#include <vector>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/kernels/conv/residual_parts.cuh"
#include "gpu/nvidia/kernels/count.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/nets/rife/tables.h"

namespace kirari::gpu::cuda::rife::head {

using conv_native::Acc;
using conv_native::Frag;
using resident::as_half2;
using resident::as_word;
using resident::sts64;
using residual::as;
using residual::Eight;
using residual::eight;
using residual::Four;
using residual::over;
using residual::Wide;
using residual::words;

// --- Parameters ---

// A table of flows (tables.h) as the last block reads it.
struct Before {
  const char* data = nullptr;
  int bottom = 0, right = 0;  // its last row and its last column
  int row = 0;                // bytes
};

// Of the two kernels, this one and that of head_direct.cuh. A pixel of the input gives two outputs each way,
// and an output two texels.
struct Params {
  const char* in = nullptr;  // the pixel (0, 0): halves by pixel, a frame of zeros around the image
  int row = 0;               // bytes
  int height = 0, width = 0;
  const uint4* w = nullptr;  // pack
  int rows = 0, units = 0;   // in a strip of the image, in all of them
  unsigned by_rows = 0;      // residual::inverse of rows
  unsigned by_items = 0;     // head_direct.cuh: of rows + 2
  unsigned zero = 0;         // always: the compiler does not know it, which keeps values out of the registers
  // The blocks of a slice of the outputs, up to there.
  int end[3] = {};  // NOLINT(modernize-avoid-c-arrays): read in a kernel
  void* flow = nullptr;
  void* mask = nullptr;
  void* features = nullptr;
  bool add = false;            // head_direct.cuh: the flow adds to what the table holds
  Before before[kFlowTables];  // NOLINT(modernize-avoid-c-arrays): the last block, the flows of the others
  Dead dead;
};

// --- Geometry ---

// A unit: a row of cells, whose pixels are the rows of the products by pairs of columns. A cell lies between
// two pairs, and the last pair of a unit is the first of the next one: fifteen cells, sixteen at the right
// edge.
inline constexpr int kPairs = 16, kAcross = kPairs - 1;
inline constexpr int kPoints = 3, kParities = 2;
inline constexpr int kMultipliers = 12, kMovers = 4, kWarps = kMultipliers + kMovers, kThreads = kWarps * 32;
inline constexpr int kStep = 32;                      // inputs multiplied by a warp before it waits
inline constexpr int kReaders = kPoints * kParities;  // warps that multiply a same step
inline constexpr int kBringers = 4;                   // warps that bring the pixels of a step
inline constexpr int kAhead = 2;                      // steps
// Shared memory: eight places of sixteen bytes for a pair, and as many for a cell. One more between two of
// them: the lanes of an ldmatrix or of a store then fall on different banks.
inline constexpr int kStride = 144;
__host__ __device__ constexpr int place(int j, int at) {
  return j * kStride + at * 16;
}
// What the sums of the five tiles of a warp start from, twice the same word for the two halves of the rows:
// zeros, then the biases of each warp of the middle point.
inline constexpr int kTiles = 5, kStart = kTiles * 4 * 8, kStarts = (1 + kMultipliers / kPoints) * kStart;
inline constexpr int kCounts = 128;

template <int Cin>
struct Shape {
  static constexpr int kSteps = Cin / kStep;             // of a unit
  static constexpr int kSets = kMultipliers / kReaders;  // of warps, which take the steps in turn
  static_assert(Cin % kStep == 0 && (kSteps == 1 || kSteps == kSets));
  // The pixels of a step at the points of the rows: a pair more, which the sixteenth cell reads for texels
  // outside the image.
  static constexpr int kPoint = (kPairs + 1) * kStride, kPixels = kPoints * kPoint, kPixelBuffers = 4;
  static_assert(kAhead < kPixelBuffers);
  // Its sums, by point and by parity: sixteen bytes for each column of texels of a cell, then four, those of
  // the fifth tile.
  static constexpr int kCells = kPairs * kStride, kFifths = kReaders * kCells, kSums = kFifths + kFifths / 4;
  static constexpr int sum_buffers(bool turing) { return turing ? 2 : 4; }
  static constexpr int counts(bool turing) { return kPixelBuffers * kPixels + sum_buffers(turing) * kSums; }
  static constexpr int shared(bool turing) { return counts(turing) + kCounts + kStarts; }
};

inline void cut(Params& p, int height, int width) {
  p.height = height;
  p.width = width;
  p.rows = height / 2 + 1;
  p.units = p.rows * ((width / 2 + kAcross - 1) / kAcross);
  p.by_rows = residual::inverse(p.rows);
}

// --- Block ---

template <int Cin, bool Last, Acc A>
struct Worker {
  using S = Shape<Cin>;
  static constexpr int kSteps = S::kSteps;
  const Params& p;
  const std::uint32_t base;
  const int thread, warp, lane;
  const int slice, first, units;

  __device__ __forceinline__ Worker(const Params& params, unsigned char* raw, int of, int from, int count)
      : p(params),
        base(ptx::smem_u32(raw)),
        thread(static_cast<int>(threadIdx.x)),
        warp(thread >> 5),
        lane(thread & 31),
        slice(of),
        first(from),
        units(count) {}

  // The buffers of the step t, and who is done with them.
  static constexpr int kP = S::kPixelBuffers, kS = S::sum_buffers(resident::kTuring);
  static constexpr int kCountsAt = S::counts(resident::kTuring), kStartsAt = kCountsAt + kCounts;
  __device__ __forceinline__ static unsigned slot(int t, int buffers) {
    return static_cast<unsigned>(t) % static_cast<unsigned>(buffers);
  }
  __device__ __forceinline__ static int uses(int t, int buffers) {
    return static_cast<int>(static_cast<unsigned>(t) / static_cast<unsigned>(buffers));
  }
  __device__ __forceinline__ std::uint32_t pixels(int t) const {
    return base + slot(t, kP) * static_cast<unsigned>(S::kPixels);
  }
  __device__ __forceinline__ std::uint32_t sums(int t) const {
    return base + static_cast<unsigned>(kP * S::kPixels) + slot(t, kS) * static_cast<unsigned>(S::kSums);
  }
  __device__ __forceinline__ Count count(int kind, unsigned at) const {
    return Count(base + static_cast<unsigned>(kCountsAt + kind * 32) + at * 4);
  }
  __device__ __forceinline__ Count brought(int t) const { return count(0, slot(t, kP)); }
  __device__ __forceinline__ Count freed(int t) const { return count(1, slot(t, kP)); }
  __device__ __forceinline__ Count multiplied(int t) const { return count(2, slot(t, kS)); }
  __device__ __forceinline__ Count emptied(int t) const { return count(3, slot(t, kS)); }

  // --- Pixels: a thread brings eight channels of a column, at the points of the rows ---

  using Column = Eight[kPoints];
  struct Spot {
    int strip, row;
  };
  __device__ __forceinline__ Spot spot(int u) const {
    const int strip = over(first + u, p.by_rows);
    return {strip, first + u - strip * p.rows};
  }
  // The thread, found again at each step rather than kept.
  __device__ __forceinline__ int self(int t) const {
    return thread + static_cast<int>(static_cast<unsigned>(t) & p.zero);
  }
  // Its column among the 32 of a unit. Its channels: the eight id & 3 of the step.
  __device__ __forceinline__ static int column_of(int id) {
    return (id >> 5 & 3) * 2 + (id >> 3 & 3) * 8 + (id >> 2 & 1);
  }
  __device__ __forceinline__ void ask(int t, Column& e) const {
    const int u = static_cast<int>(static_cast<unsigned>(t) / kSteps), id = self(t);
    const Spot at = spot(u);
    const int x = min(2 * kAcross * at.strip - 1 + column_of(id), p.width), y = 2 * at.row - 1;
    const int c = (t - u * kSteps) * kStep + (id & 3) * 8;
    const char* row = p.in + (static_cast<long>(y) * p.row + (x * Cin + c) * 2);
#pragma unroll
    for (int r = 0; r < kPoints; ++r) {
      e[r] = residual::load(row);
      if (y + r < p.height) row += p.row;
    }
  }
  // seen: what the count of those who are done with the buffer showed earlier.
  __device__ __forceinline__ void put(int t, const Column& e, int seen) const {
    const int id = self(t), x = column_of(id);
    freed(t).doze(uses(t, kP) * (kReaders * 32), seen);
    const std::uint32_t to = pixels(t) + static_cast<std::uint32_t>(place(x >> 1, (x & 1) * 4 + (id & 3)));
    ptx::sts128(to, words(e[0] - e[1]));
    ptx::sts128(to + S::kPoint, words(e[1]));
    ptx::sts128(to + 2 * S::kPoint, words(e[2] - e[1]));
    brought(t).done();
  }

  // --- Multipliers ---

  // Tiles: of eight outputs, four that make sixteen bytes for a column of texels, and one more.
  template <int Tiles>
  using Held = uint2[2][Tiles][kPoints];  // by sixteen inputs
  using Pixels = std::uint32_t[2][kPoints][4];

  // Where the weights of a warp are, in fragments: those of a slice after those of the one before.
  __device__ __forceinline__ static int role(int slice, int step, int parity, int k) {
    constexpr int kFive = kTiles * kPoints + 2, kFour = (kTiles - 1) * kPoints + 1;
    const int r = (step * kParities + parity) * kPoints + k;
    return slice == 0 ? r * kFive : kReaders * kSteps * (kFive + (slice - 1) * kFour) + r * kFour;
  }
  // The biases go with the point that counts once in every output, the middle one both ways.
  template <int Tiles>
  __device__ __forceinline__ void weights(int role, bool biased, std::uint32_t start, Held<Tiles>& b) const {
    const uint4* const from = p.w + role * 32 + lane;
#pragma unroll
    for (int n = 0; n < Tiles; ++n)
#pragma unroll
      for (int x = 0; x < kPoints; ++x) {
        const uint4 v = __ldg(from + (n * kPoints + x) * 32);
        b[0][n][x] = {v.x, v.y};
        b[1][n][x] = {v.z, v.w};
      }
    if (biased && lane < 4) {
      const uint4 v = __ldg(from + Tiles * kPoints * 32);
      const uint4 fifth = Tiles == kTiles ? __ldg(from + (Tiles * kPoints + 1) * 32) : v;
      sts64(start, v.x, v.x);
      sts64(start + 32, v.y, v.y);
      sts64(start + 64, v.z, v.z);
      sts64(start + 96, v.w, v.w);
      sts64(start + 128, fifth.x, fifth.x);
    }
    __syncwarp();
  }
  // The points of the columns. A lane of an mma reads the pairs lane % 16.
  __device__ __forceinline__ void points(std::uint32_t from, Pixels& a) const {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const std::uint32_t at = from + static_cast<std::uint32_t>(i * 32);
      std::uint32_t e[3][4];
      ptx::ldmatrix4(e[0], at);
      ptx::ldmatrix4(e[1], at + 64);
      ptx::ldmatrix4(e[2], at + kStride);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        a[i][0][q] = as_word(__hsub2(as_half2(e[0][q]), as_half2(e[1][q])));
        a[i][1][q] = e[1][q];
        a[i][2][q] = as_word(__hsub2(as_half2(e[2][q]), as_half2(e[1][q])));
      }
    }
  }
  __device__ __forceinline__ static void begin(Frag<A>& sum, uint2 bias) {
    if constexpr (A == Acc::kF16) {
      sum.r[0] = bias.x;
      sum.r[1] = bias.y;
    } else {
      const float2 v = ptx::unpack_half2(bias.x);
      sum.r[0] = sum.r[2] = v.x;
      sum.r[1] = sum.r[3] = v.y;
    }
  }
  __device__ __forceinline__ static __half2 both(const Frag<A>& x, const Frag<A>& y, int h) {
    if constexpr (A == Acc::kF16) {
      return __hadd2(as_half2(x.r[h]), as_half2(y.r[h]));
    } else {
      const float2 a = x.pair(h), b = y.pair(h);
      return __floats2half2_rn(a.x + b.x, a.y + b.y);
    }
  }
  // The sums of a step, back from the points of the columns. A lane has the cells lane / 4 and lane / 4 + 8,
  // and two of their columns of texels.
  template <int Tiles>
  __device__ __forceinline__ void products(const Pixels& a, const Held<Tiles>& b, std::uint32_t start,
                                           std::uint32_t sums, std::uint32_t to) const {
    Four kept[2][2];  // of an even tile: by column of the cell, by half of the rows
#pragma unroll
    for (int n = 0; n < Tiles; ++n) {
      Frag<A> sum[kPoints];
#pragma unroll
      for (int x = 0; x < kPoints; ++x) sum[x].clear();
      begin(sum[1], resident::lds64_words(start + static_cast<std::uint32_t>(n * 32)));
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int x = 0; x < kPoints; ++x) sum[x].mma(a[i][x], b[i][n][x].x, b[i][n][x].y);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const __half2 near = both(sum[0], sum[1], h), far = both(sum[1], sum[2], h);
        if (n + 1 == kTiles) {
          const std::uint32_t at = sums + (to >> 2U) + static_cast<unsigned>(S::kFifths + h * 2 * kStride);
          asm volatile("st.shared.u32 [%0], %1;" ::"r"(at), "r"(as_word(near)) : "memory");
          asm volatile("st.shared.u32 [%0], %1;" ::"r"(at + 16), "r"(as_word(far)) : "memory");
        } else if (n % 2 == 0) {
          kept[0][h].a = near;
          kept[1][h].a = far;
        } else {
          const std::uint32_t at = sums + to + static_cast<unsigned>(h * 8 * kStride + n / 2 * 8);
          sts64(at, {kept[0][h].a, near});
          sts64(at + 64, {kept[1][h].a, far});
        }
      }
    }
  }
  template <int Tiles>
  __device__ __forceinline__ void multiply() const {
    const int k = warp % kPoints, parity = warp / kPoints % kParities, set = warp / kReaders;
    const std::uint32_t start =
        base + static_cast<unsigned>(kStartsAt + (k == 1 ? 1 + warp / kPoints : 0) * kStart + (lane & 3) * 8);
    Held<Tiles> b;
    weights<Tiles>(role(slice, kSteps == 1 ? 0 : set, parity, k), k == 1, start, b);
    const auto from = static_cast<std::uint32_t>(k * S::kPoint + place(lane & 15, lane >> 4));
    const auto to =
        static_cast<std::uint32_t>((k * kParities + parity) * S::kCells + place(lane >> 2, lane & 3));
    constexpr int kTeams = kMultipliers / kBringers;
    const int steps = units * kSteps;
    int next = S::kSets + warp / kBringers;  // the movers bring the first ones
    const auto bring = [&](int until) {
#pragma unroll 1
      for (; next < min(until, steps); next += kTeams) {
        const int seen = freed(next).look();
        Column e;
        ask(next, e);
        put(next, e, seen);
      }
    };
#pragma unroll 1
    for (int step = set; step < steps; step += S::kSets) {
      bring(step + kAhead + 1);
      brought(step).doze((uses(step, kP) + 1) * kBringers * 32);
      Pixels a;
      points(pixels(step) + from, a);
      freed(step).done();
      emptied(step).doze(uses(step, kS) * kMovers * 32);
      products<Tiles>(a, b, start, sums(step), to);
      multiplied(step).done();
    }
    bring(steps);
  }

  // --- Movers: a lane has a column of texels, eight for a cell, from two before its middle pixel ---

  using Sum = std::conditional_t<kSteps == 1, Eight, Wide>;  // over the steps
  struct Totals {
    Sum of[kParities][2];  // by row of pixels of the cell
    float fifth[kParities][2][2];
  };
  __device__ __forceinline__ int cell() const { return 4 * (warp - kMultipliers) + (lane >> 3); }
  __device__ __forceinline__ int column() const { return lane & 7; }
  // Over the inputs and the points of the rows. Fifth: the slice has a fifth tile.
  template <bool Fifth>
  __device__ __forceinline__ void take(int u, Totals& to) const {
    // The place of its column among the outputs: parity, then column of the output.
    const auto from = static_cast<std::uint32_t>(place(cell(), (lane & 4) + (~lane & 2) + (lane & 1)));
    Sum point[kParities][kPoints];
    __half2 other[kParities][kPoints];
#pragma unroll
    for (int h = 0; h < kSteps; ++h) {
      const int t = u * kSteps + h;
      multiplied(t).doze((uses(t, kS) + 1) * kReaders * 32);
      const std::uint32_t s = sums(t);
#pragma unroll
      for (int g = 0; g < kParities; ++g)
#pragma unroll
        for (int k = 0; k < kPoints; ++k) {
          const int cells = (k * kParities + g) * S::kCells;
          const Sum q = as<Sum>(eight(ptx::lds128(s + from + static_cast<unsigned>(cells))));
          point[g][k] = h == 0 ? q : point[g][k] + q;
          if constexpr (Fifth) {
            std::uint32_t w;
            asm volatile("ld.shared.u32 %0, [%1];"
                         : "=r"(w)
                         : "r"(s + from / 4 + static_cast<unsigned>(S::kFifths + cells / 4)));
            other[g][k] = h == 0 ? as_half2(w) : __hadd2(other[g][k], as_half2(w));
          }
        }
      emptied(t).done();
    }
#pragma unroll
    for (int g = 0; g < kParities; ++g)
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        to.of[g][q] = point[g][q] + point[g][q + 1];
        if constexpr (Fifth) {
          const float2 v = __half22float2(__hadd2(other[g][q], other[g][q + 1]));
          to.fifth[g][q][0] = v.x;
          to.fifth[g][q][1] = v.y;
        }
      }
  }
  // The pixels of the first steps, while the multipliers load their weights.
  using Early = Column[S::kSets];
  __device__ __forceinline__ void ask_early(Early& e) const {
#pragma unroll
    for (int t = 0; t < S::kSets; ++t)
      if (t < units * kSteps) ask(t, e[t]);
  }
  __device__ __forceinline__ void put_early(const Early& e) const {
#pragma unroll
    for (int t = 0; t < S::kSets; ++t)
      if (t < units * kSteps) put(t, e[t], 0);
  }

  // Where the lane writes: the texel of its column in the first of the eight rows of a cell.
  struct Place {
    int strip, row;  // of the cell
    int x;
    bool live;
    unsigned at;
  };
  __device__ __forceinline__ void enter(Place& o, int strip) const {
    o.strip = strip;
    o.x = 8 * (kAcross * strip + cell()) - 2 + column();
    // The sixteenth cell only counts at the right edge.
    o.live = resident::within(o.x, 4 * p.width) && (cell() < kAcross || 2 * kAcross * (strip + 1) >= p.width);
    o.at = static_cast<unsigned>((8 * o.row - 2) * 4 * p.width + o.x);
  }
  __device__ __forceinline__ Place start() const {
    const Spot s = spot(0);
    Place o;
    o.row = s.row;
    enter(o, s.strip);
    return o;
  }
  // The next unit; true in another strip.
  __device__ __forceinline__ bool next(Place& o) const {
    if (++o.row < p.rows) {
      o.at += static_cast<unsigned>(32 * p.width);
      return false;
    }
    o.row = 0;
    enter(o, o.strip + 1);
    return true;
  }
  template <class T>
  __device__ __forceinline__ static void write(void* to, unsigned bytes, T v) {
    *reinterpret_cast<T*>(static_cast<char*>(to) + static_cast<std::size_t>(bytes)) = v;
  }
  // A cell of the flow and of the mask, whose first two rows are above the image in its first row of cells,
  // and the last six below it in the last one.
  struct Motion {
    uint2 flow[8];
    __half2 mask[4];  // two rows each
  };
  __device__ __forceinline__ void write_motion(const Place& o, const Motion& m) const {
    const auto row = static_cast<unsigned>(4 * p.width);
#pragma unroll
    for (int part = 0; part < 2; ++part)
      if (o.live && (part == 0 ? o.row > 0 : o.row < p.rows - 1))
#pragma unroll
        for (int r = part == 0 ? 0 : 2; r < (part == 0 ? 2 : 8); ++r) {
          const unsigned at = o.at + static_cast<unsigned>(r) * row;
          write(p.flow, at * 8, m.flow[r]);
          write(p.mask, at * 2, static_cast<unsigned short>(as_word(m.mask[r / 2]) >> (r % 2 * 16)));
        }
  }

  // The outputs of the row of texels r of a cell: the rows of outputs alternate, the odd one first.
  struct Row {
    int parity, pixel, texel;
  };
  __device__ __forceinline__ static Row row_of(int r) { return {1 - (r >> 1 & 1), r >> 2, r & 1}; }
  // The four values of the flow of the block there.
  __device__ __forceinline__ static float4 flow_of(const Totals& m, const Row& r) {
    const Wide v = as<Wide>(m.of[r.parity][r.pixel]);
    const int at = 4 * r.texel;
    return {v.of[at], v.of[at + 1], v.of[at + 2], v.of[at + 3]};
  }

  // --- Tables ---

  __device__ __forceinline__ void move_motion() const {
    Early e;
    ask_early(e);
    Place o = start();
    put_early(e);
#pragma unroll 1
    for (int u = 0; u < units; ++u) {
      Totals m;
      take<true>(u, m);
      if (u != 0) next(o);
      Motion motion;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const Row row = row_of(r);
        const float4 v = flow_of(m, row);
        motion.flow[r] = {as_word(__floats2half2_rn(v.x, v.y)), as_word(__floats2half2_rn(v.z, v.w))};
        const float (&mask)[2] = m.fifth[row.parity][row.pixel];
        if (row.texel == 0) motion.mask[r / 2] = __floats2half2_rn(mask[0], mask[1]);
      }
      write_motion(o, motion);
    }
  }
  // The features: a slice has the outputs of one parity of the rows.
  __device__ __forceinline__ void move_features() const {
    Early e;
    ask_early(e);
    Place o = start();
    put_early(e);
    const int parity = slice - 1;
    const auto row = static_cast<unsigned>(4 * p.width);
#pragma unroll 1
    for (int u = 0; u < units; ++u) {
      Totals m;
      take<false>(u, m);
      if (u != 0) next(o);
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const bool inside = q == 1 || parity == 0 ? o.row < p.rows - 1 : o.row > 0;
        if (o.live && inside)
#pragma unroll
          for (int texel = 0; texel < 2; ++texel)
            write(p.features, (o.at + static_cast<unsigned>(2 * (2 * q + 1 - parity) + texel) * row) * 16,
                  words(as<Eight>(m.of[texel][q])));
      }
    }
  }

  // --- End of the network ---

  // The flows of the blocks before, enlarged at the column of the lane: the rows of their tables that a cell
  // needs, three of the scale 8, three of the scale 4, six of the scale 2.
  struct Past {
    const Params& p;
    unsigned left[kFlowTables], right[kFlowTables];  // bytes
    float far[kFlowTables];
    float of[12][4];
    uint2 asked[7][2];

    __device__ __forceinline__ static constexpr int rows(int j) { return j == 2 ? 6 : 3; }
    __device__ __forceinline__ static constexpr int shared(int j) { return j == 1 ? 1 : 2; }  // with the next
    // The first row of the cells of the row g: g − 1 at the scale 8, 2g − 1 at the scale 4, 4g − 2 at the 2.
    __device__ __forceinline__ static int first(int j, int g) {
      return j == 2 ? 4 * g - 2 : j == 1 ? 2 * g - 1 : g - 1;
    }

    __device__ __forceinline__ void column(int x) {
#pragma unroll
      for (int j = 0; j < kFlowTables; ++j) {
        const int scale = 8 >> j, v = 2 * x + 1 - scale, c = v >> (4 - j);  // table_scale
        left[j] = static_cast<unsigned>(min(max(c, 0), p.before[j].right)) * 8;
        right[j] = static_cast<unsigned>(min(max(c + 1, 0), p.before[j].right)) * 8;
        far[j] = static_cast<float>(v & (2 * scale - 1)) * (1.F / static_cast<float>(2 * scale));
      }
    }
    __device__ __forceinline__ void ask(int j, int y, uint2 (&to)[2]) const {
      const Before& f = p.before[j];
      const auto row = static_cast<unsigned>(min(max(y, 0), f.bottom) * f.row);
      to[0] = __ldg(reinterpret_cast<const uint2*>(f.data + static_cast<std::size_t>(row + left[j])));
      to[1] = __ldg(reinterpret_cast<const uint2*>(f.data + static_cast<std::size_t>(row + right[j])));
    }
    __device__ __forceinline__ void blend(int j, const uint2 (&v)[2], float (&to)[4]) const {
      const float2 a0 = __half22float2(as_half2(v[0].x)), a1 = __half22float2(as_half2(v[0].y));
      const float2 b0 = __half22float2(as_half2(v[1].x)), b1 = __half22float2(as_half2(v[1].y));
      to[0] = fmaf(far[j], b0.x - a0.x, a0.x);
      to[1] = fmaf(far[j], b0.y - a0.y, a0.y);
      to[2] = fmaf(far[j], b1.x - a1.x, a1.x);
      to[3] = fmaf(far[j], b1.y - a1.y, a1.y);
    }
    // At the first cell of a strip, or of the block: the rows it would share with the one above.
    __device__ __forceinline__ void begin(int x, int g) {
      column(x);
      uint2 v[5][2];
      int n = 0;
#pragma unroll
      for (int j = 0; j < kFlowTables; ++j)
#pragma unroll
        for (int i = 0; i < shared(j); ++i) ask(j, first(j, g) + i, v[n++]);
      n = 0;
#pragma unroll
      for (int j = 0; j < kFlowTables; ++j)
#pragma unroll
        for (int i = 0; i < shared(j); ++i) blend(j, v[n++], of[3 * j + i]);
    }
    // The others.
    __device__ __forceinline__ void ask(int g) {
      int n = 0;
#pragma unroll
      for (int j = 0; j < kFlowTables; ++j)
#pragma unroll
        for (int i = shared(j); i < rows(j); ++i) ask(j, first(j, g) + i, asked[n++]);
    }
    __device__ __forceinline__ void enter() {
      int n = 0;
#pragma unroll
      for (int j = 0; j < kFlowTables; ++j)
#pragma unroll
        for (int i = shared(j); i < rows(j); ++i) blend(j, asked[n++], of[3 * j + i]);
    }
    __device__ __forceinline__ void leave() {
#pragma unroll
      for (int j = 0; j < kFlowTables; ++j)
#pragma unroll
        for (int i = 0; i < shared(j); ++i)
#pragma unroll
          for (int c = 0; c < 4; ++c) of[3 * j + i][c] = of[3 * j + rows(j) - shared(j) + i][c];
    }
    // v + the flow of the component c, in pixels of the image, at the row r of the eight.
    __device__ __forceinline__ float over(float v, int r, int c) const {
      const int i2 = 6 + ((r + 1) >> 1), i4 = 3 + (r >> 2), i8 = r < 6 ? 0 : 1;
      const float f2 = (r & 1) != 0 ? .25F : .75F, f4 = static_cast<float>(2 * (r & 3) + 1) / 8.F;
      const float f8 = static_cast<float>(r < 6 ? 5 + 2 * r : 2 * r - 11) / 16.F;
      v = fmaf(of[i8][c], 8.F * (1.F - f8), v);
      v = fmaf(of[i8 + 1][c], 8.F * f8, v);
      v = fmaf(of[i4][c], 4.F * (1.F - f4), v);
      v = fmaf(of[i4 + 1][c], 4.F * f4, v);
      v = fmaf(of[i2][c], 2.F * (1.F - f2), v);
      return fmaf(of[i2 + 1][c], 2.F * f2, v);
    }
  };
  __device__ __forceinline__ static float sigmoid(float v) {
    return ptx::inverse_fast(1.F + ptx::exp2_fast(v * -1.44269504F));  // e^-v
  }
  __device__ __forceinline__ void move_end() const {
    Early e;
    ask_early(e);
    Place o = start();
    Past past{p};
    past.begin(o.x, o.row);
    past.ask(o.row);
    put_early(e);
#pragma unroll 1
    for (int u = 0; u < units; ++u) {
      Totals m;
      take<true>(u, m);
      past.enter();
      Motion motion;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float4 v = flow_of(m, row_of(r));
        motion.flow[r] = {as_word(__floats2half2_rn(past.over(v.x, r, 0), past.over(v.y, r, 1))),
                          as_word(__floats2half2_rn(past.over(v.z, r, 2), past.over(v.w, r, 3)))};
      }
#pragma unroll
      for (int r = 0; r < 8; r += 2) {
        const Row row = row_of(r);
        const float (&mask)[2] = m.fifth[row.parity][row.pixel];
        motion.mask[r / 2] = __floats2half2_rn(sigmoid(mask[0]), sigmoid(mask[1]));
      }
      const Place now = o;
      if (u + 1 < units) {
        past.leave();
        if (next(o)) past.begin(o.x, o.row);
        past.ask(o.row);
      }
      write_motion(now, motion);
    }
  }
};

// Last: the end of the network; otherwise the tables, by three slices, the flow and the mask, then the
// features. A: the sums of the tensor cores. Throws: with what p.dead holds to throw away.
template <int Cin, bool Last, Acc A, bool Throws>
__global__ void __launch_bounds__(kThreads, 1) head(const Params p) {
  extern __shared__ __align__(128) unsigned char raw[];
  if constexpr (Throws) discard(p.dead);
  using W = Worker<Cin, Last, A>;
  const int block = static_cast<int>(blockIdx.x);
  int slice = 0, from = 0;
  if constexpr (!Last) {
    slice = block >= p.end[1] ? 2 : block >= p.end[0] ? 1 : 0;
    from = slice == 0 ? 0 : p.end[slice - 1];
  }
  const int blocks = p.end[slice] - from, rank = block - from;
  const int each = static_cast<int>(static_cast<unsigned>(p.units) / static_cast<unsigned>(blocks));
  const int more = p.units - each * blocks;
  const W worker(p, raw, slice, rank * each + min(rank, more), each + (rank < more ? 1 : 0));
  // The counts, and what the sums without a bias start from, which follows them.
  if (threadIdx.x < (kCounts + kStart) / 16)
    ptx::sts128(worker.base + W::kCountsAt + threadIdx.x * 16, make_uint4(0U, 0U, 0U, 0U));
  __syncthreads();
  if (worker.warp < kMultipliers) {
    if (Last || slice == 0)
      worker.template multiply<kTiles>();
    else
      worker.template multiply<kTiles - 1>();
  } else {
    if constexpr (Last)
      worker.move_end();
    else if (slice == 0)
      worker.move_motion();
    else
      worker.move_features();
  }
}

// --- Weights ---

// The weights as the warps read them, slice by slice, and their biases. weight(output, row and column of the
// 4 × 4, input) and bias(output). An output is 4z + 2 (row & 1) + (column & 1), of a texel, for the channel
// z: four of the flow, the mask, eight features.
template <int Cin, bool Last, class Weight, class Bias>
std::vector<std::uint32_t> pack(const Weight& weight, const Bias& bias) {
  const auto half = [](float v) -> std::uint32_t { return __half_as_ushort(__float2half_rn(v)); };
  // At a point of the rows and of the columns: the taps 3 − p and 1 − p of the parity p, or their sum.
  const auto at_point = [&](int o, int py, int px, int ky, int kx, int c) {
    const auto two = [](int k, float near, float far) { return k == 0 ? near : k == 1 ? near + far : far; };
    const auto row = [&](int y) { return two(kx, weight(o, y, 3 - px, c), weight(o, y, 1 - px, c)); };
    return two(ky, row(3 - py), row(1 - py));
  };
  // The output of the column g of the tile n.
  const auto output = [](int slice, int parity, int n, int g) {
    const int sx = g / 2 % 2, e = g % 2;
    if (slice != 0) return 4 * (5 + 2 * n + e) + 2 * parity + sx;
    return n + 1 < kTiles ? 4 * (n % 2 * 2 + e) + 2 * (n / 2) + sx : 4 * 4 + 2 * e + sx;
  };
  std::vector<std::uint32_t> to;
  const auto warp = [&](int slice, int step, int parity, int ky) {
    const int tiles = slice == 0 ? kTiles : kTiles - 1, py = slice == 0 ? parity : slice - 1;
    for (int i = 0; i < tiles * kPoints * 32 * 4; ++i) {
      const int n = i / (kPoints * 128), kx = i / 128 % kPoints, lane = i / 4 % 32, word = i % 4;
      const int o = output(slice, parity, n, lane / 4);
      const int c = step * kStep + word / 2 * 16 + 2 * (lane % 4) + word % 2 * 8;
      to.push_back(half(at_point(o, py, lane / 16, ky, kx, c)) |
                   half(at_point(o, py, lane / 16, ky, kx, c + 1)) << 16U);
    }
    for (int i = 0; i < (tiles + 3) / 4 * 32 * 4; ++i) {
      const int n = i / 128 * 4 + i % 4, g = i / 4 % 4 * 2;
      const bool any = n < tiles && step == 0 && ky == 1;
      to.push_back(any ? half(bias(output(slice, parity, n, g))) | half(bias(output(slice, parity, n, g + 1)))
                                                                       << 16U
                       : 0U);
    }
  };
  for (int slice = 0; slice < (Last ? 1 : 3); ++slice)
    for (int step = 0; step < Cin / kStep; ++step)
      for (int i = 0; i < kReaders; ++i) warp(slice, step, i / kPoints, i % kPoints);
  return to;
}

}  // namespace kirari::gpu::cuda::rife::head
