// Sections: Geometry; Block; Weights.
//
// The residual layer of the coarse blocks of the interpolation networks, 128 or 192 channels,
// y = PReLU(x + β · 3×3(x)), with its nine products per pixel (docs/cuda-kernels.md, "Residual layers"). What
// the first blocks of a network get wrong, all the others start from: the created image shows the rounding
// noise of these layers. The tensor cores add in halves the products of one tap for 32 or 48 inputs, with the
// weights of the model; everything after that is in f32, and what a pixel loses when it is rounded goes to
// the next layer beside it.
//
// A block keeps in registers the weights of sixteen outputs (a slice of the layer) for all the inputs, a
// quarter to each of its four multipliers, one on each sub-core. It goes down strips of sixteen pixels by
// jobs of two rows. A multiplier keeps in registers the last two rows of its inputs: with those of a job, it
// makes the products of a cell, sixteen pixels across and two rows down, one row above those it has just
// read. The first job of a strip only brings the two rows that its first cell needs.
//
// A job has a buffer: the pixels of its two rows, then in the same place the sums of its cell, apart for each
// multiplier. Four more warps, the movers, bring the pixels in and take the sums away.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <vector>

#include "gpu/nvidia/kernels/conv/residual_parts.cuh"
#include "gpu/nvidia/kernels/conv/winograd.cuh"
#include "gpu/nvidia/kernels/count.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"

namespace kirari::gpu::cuda::residual::direct {

// --- Geometry ---

inline constexpr int kAcross = 16, kDown = 2;  // pixels of a cell
inline constexpr int kSpan = kAcross + 2;      // pixels read across
inline constexpr int kInputs = 16;             // of an mma
inline constexpr int kOutputs = 16, kTiles = kOutputs / 8;
inline constexpr int kPast = kSpan;  // pixels read, at most, past the last one of a tensor
inline constexpr int kMultipliers = 4, kMovers = 4, kWarps = kMultipliers + kMovers, kThreads = kWarps * 32;

template <int Cin>
struct Shape {
  static constexpr int kSixteens = Cin / kInputs, kMine = kSixteens / kMultipliers;  // of a multiplier
  static_assert(Cin == kMine * kMultipliers * kInputs);
  // Sixteen inputs of a buffer: a row, then the other. From a part to the next, 32 bytes more than a number
  // of 128: the pieces of a pixel that a mover writes together are on distinct banks.
  static constexpr int kRow = kSpan * kInputs * 2, kPart = kDown * kRow + 32;
  // The parts of a multiplier, and in their place its sums: a row of a part takes those of eight pixels of
  // the same row of the cell. The mover that brings a row in and takes its sums away writes where it alone
  // has read.
  static constexpr int kQuarter = kMine * kPart;
  static_assert(8 * kOutputs * 4 <= kRow && kAcross / 8 <= kMine);
  static constexpr int kBuffer = (kSixteens * kPart + 127) / 128 * 128, kBuffers = 4;
  static constexpr int kCounts = kBuffers * kBuffer, kShared = kCounts + 32;
  // Two movers to a job, one per row; the teams take the jobs in turn, so the same buffers.
  static constexpr int kTeams = kMovers / kDown;
  static_assert(kBuffers % kTeams == 0);
};

// Where a part keeps the eight channels `half` of the pixel j of a row: the eight pixels an ldmatrix reads
// are on distinct banks.
__host__ __device__ constexpr int place(int j, int half) {
  return j * 32 + ((half ^ (j >> 2 & 1)) << 4);
}

// A unit is a cell; a strip has as many jobs and one more.
inline void cut(Params& p, int height, int width) {
  p.height = height;
  p.width = width;
  p.rows = (height + kDown - 1) / kDown;
  p.strips = (width + kAcross - 1) / kAcross;
  p.units = p.rows * p.strips;
  p.by_rows = inverse(p.rows);
  p.by_other = inverse(p.rows + 1);
}

// --- Block ---

template <int Cin>
struct Worker {
  using S = Shape<Cin>;
  static constexpr int kPixel = Cin * 2;

  const Params& p;
  const std::uint32_t base;
  const int warp, lane, slice;
  int down = 0;   // the rows of cells above the first one, in its strip
  int start = 0;  // the block's first job, among those of the image
  int jobs = 0;

  __device__ __forceinline__ Worker(const Params& params, unsigned char* raw, int thread, int of, int first,
                                    int units)
      : p(params), base(ptx::smem_u32(raw)), warp(thread >> 5), lane(thread & 31), slice(of) {
    const int from = over(first, p.by_rows), to = over(first + units - 1, p.by_rows);
    down = first - from * p.rows;
    start = first + from;
    jobs = units + 1 + to - from;
  }

  // The job j has the buffer j % kBuffers for the time uses(j).
  __device__ __forceinline__ static unsigned slot(int j) { return static_cast<unsigned>(j) % S::kBuffers; }
  __device__ __forceinline__ static int uses(int j) {
    return static_cast<int>(static_cast<unsigned>(j) / S::kBuffers);
  }
  __device__ __forceinline__ std::uint32_t buffer(int j) const {
    return base + slot(j) * static_cast<unsigned>(S::kBuffer);
  }
  // The pixels are there; the sums are there, and nobody reads the pixels any more.
  __device__ __forceinline__ Count fed(int j) const { return Count(base + S::kCounts + slot(j) * 4); }
  __device__ __forceinline__ Count multiplied(int j) const {
    return Count(base + S::kCounts + 16 + slot(j) * 4);
  }

  // --- Multipliers ---

  // The taps: sixteen inputs, row and column of the tap, eight outputs.
  using Held = uint2[S::kMine][3][3][kTiles];
  __device__ __forceinline__ void weights(Held& b) const {
    const uint4* const from = p.w + ((slice * S::kSixteens + warp * S::kMine) * (9 * 32) + lane);
#pragma unroll
    for (int i = 0; i < S::kMine; ++i)
#pragma unroll
      for (int tap = 0; tap < 9; ++tap) {
        const uint4 v = __ldg(from + (i * 9 + tap) * 32);
        b[i][tap / 3][tap % 3][0] = {v.x, v.y};
        b[i][tap / 3][tap % 3][1] = {v.z, v.w};
      }
  }

  // The last two rows read, under each column of the taps: sixteen pixels, one per row of an mma, for the
  // warp's inputs.
  using Line = std::uint32_t[3][S::kMine][4];
  // A row of a cell: the pixels lane / 4 and lane / 4 + 8, four outputs.
  using Sums = float[2][4];
  // Adds the products of a tap: a chain of the tensor cores for each tile of outputs.
  __device__ __forceinline__ static void tap(Sums& sum, const Line& a, const Held& b, int down, int across) {
#pragma unroll
    for (int nt = 0; nt < kTiles; ++nt) {
      std::uint32_t chain[2] = {0U, 0U};
#pragma unroll
      for (int i = 0; i < S::kMine; ++i)
        ptx::mma_f16(chain, a[across][i], b[i][down][across][nt].x, b[i][down][across][nt].y);
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        sum[k][2 * nt] += __low2float(as_half2(chain[k]));
        sum[k][2 * nt + 1] += __high2float(as_half2(chain[k]));
      }
    }
  }
  __device__ __forceinline__ void multiply() const {
    Held b;
    weights(b);
    std::uint32_t at[3];  // the pixels under each column of the taps
#pragma unroll
    for (int x = 0; x < 3; ++x)
      at[x] = static_cast<std::uint32_t>(warp * S::kQuarter + place((lane & 15) + x, lane >> 4));
    const auto to = static_cast<std::uint32_t>(warp * S::kQuarter + lane * 16);
    Line line[2];
#pragma unroll
    for (int n = 0; n < 6; ++n)
#pragma unroll
      for (int i = 0; i < S::kMine; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k) line[n / 3][n % 3][i][k] = 0U;
    const auto read = [&](std::uint32_t v, int x) {
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int i = 0; i < S::kMine; ++i)
          ptx::ldmatrix4(line[r][x][i], v + at[x] + static_cast<std::uint32_t>(r * S::kRow + i * S::kPart));
    };
    int row = down;
#pragma unroll 1
    for (int j = 0; j < jobs; ++j) {
      const std::uint32_t v = buffer(j);
      const int all = (uses(j) + 1) * kDown * 32;
      if (j == 0 || row == 0) {
        fed(j).wait(all);
        read(v, 0);
        read(v, 1);
        read(v, 2);
      } else {
        // The cell's rows are the second one held and the first one of the job. The products of the rows held
        // hide the wait for the others, then the time they take to come.
        Sums sum[kDown];
#pragma unroll
        for (int n = 0; n < kDown * 8; ++n) sum[n / 8][n / 4 % 2][n % 4] = 0.F;
        const auto held = [&](int across) {
          tap(sum[0], line[0], b, 0, across);
          tap(sum[0], line[1], b, 1, across);
          tap(sum[1], line[1], b, 0, across);
        };
        const auto fresh = [&](int across) {
          tap(sum[0], line[0], b, 2, across);
          tap(sum[1], line[0], b, 1, across);
          tap(sum[1], line[1], b, 2, across);
        };
        const int seen = fed(j).look();
        held(0);
        held(2);
        fed(j).wait(all, seen);
        read(v, 0);
        read(v, 2);
        held(1);
        read(v, 1);
        fresh(0);
        fresh(2);
        fresh(1);
#pragma unroll
        for (int r = 0; r < kDown; ++r)
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            const float (&s)[4] = sum[r][k];
            ptx::sts128(v + to + static_cast<std::uint32_t>(r * S::kRow + k * S::kPart),
                        make_uint4(__float_as_uint(s[0]), __float_as_uint(s[1]), __float_as_uint(s[2]),
                                   __float_as_uint(s[3])));
          }
      }
      multiplied(j).done();
      row = row == p.rows ? 0 : row + 1;
    }
  }

  // --- Movers ---
  //
  // Each has a row of the jobs of its team, and the same row of their cells.

  struct Spot {
    int x, y;   // the first pixel of the strip, the first row of the job
    bool cell;  // false: the job has no cell
  };
  __device__ __forceinline__ Spot spot(int j) const {
    const int job = start + j, strip = over(job, p.by_other), row = job - strip * (p.rows + 1);
    return {strip * kAcross, kDown * row - 1, j != 0 && row != 0};
  }

  // A row of pixels in the order of the memory, sixteen bytes to a lane at each round.
  static constexpr int kPixelPieces = kPixel / 16, kRowPieces = kSpan * kPixelPieces,
                       kRounds = (kRowPieces + 31) / 32;
  using Pixels = uint4[kRounds];
  using Places = std::uint32_t[kRounds];
  __device__ __forceinline__ void places(int row, Places& at) const {
#pragma unroll
    for (int i = 0; i < kRounds; ++i) {
      const int n = 32 * i + lane, pixel = n / kPixelPieces, piece = n - pixel * kPixelPieces;
      at[i] = static_cast<std::uint32_t>(row * S::kRow + place(pixel, piece & 1) + (piece >> 1) * S::kPart);
    }
  }
  __device__ __forceinline__ void ask(int j, int row, Pixels& v) const {
    const Spot s = spot(j);
    const char* const from = p.in + (static_cast<long>(s.y + row) * p.row + (s.x - 1) * kPixel + lane * 16);
#pragma unroll
    for (int i = 0; i < kRounds; ++i)
      if (32 * i + lane < kRowPieces) v[i] = __ldg(reinterpret_cast<const uint4*>(from + i * 512));
  }
  __device__ __forceinline__ void put(int j, const Places& at, const Pixels& v) const {
    const std::uint32_t to = buffer(j);
#pragma unroll
    for (int i = 0; i < kRounds; ++i)
      if (32 * i + lane < kRowPieces) ptx::sts128(to + at[i], v[i]);
    fed(j).done();
  }

  // A lane has eight outputs of a pixel of the cell, in the row above the job's. Those past the image stay
  // unwritten: the frame keeps its zeros.
  __device__ __forceinline__ int output() const { return slice * kOutputs + (lane & 1) * 8; }
  __device__ __forceinline__ long pixel(const Spot& s, int row) const {
    return static_cast<long>(s.y - 1 + row) * p.row + ((s.x + (lane >> 1)) * kPixel + output() * 2);
  }
  __device__ __forceinline__ static Wide floats(std::uint32_t at) {
    const uint4 a = ptx::lds128(at), b = ptx::lds128(at + 16);
    return {{__uint_as_float(a.x), __uint_as_float(a.y), __uint_as_float(a.z), __uint_as_float(a.w),
             __uint_as_float(b.x), __uint_as_float(b.y), __uint_as_float(b.z), __uint_as_float(b.w)}};
  }
  // own: the pixel, in the two halves that the layer before left.
  __device__ __forceinline__ void take_sums(int j, int row, const Spot& s, const Eight (&own)[2],
                                            const Wide& scale, const Wide& bias) const {
    const std::uint32_t from =
        buffer(j) + static_cast<std::uint32_t>(row * S::kRow + (lane >> 4) * S::kPart + (lane & 15) * 32);
    Wide sum = floats(from);
#pragma unroll
    for (int i = 1; i < kMultipliers; ++i)
      sum = sum + floats(from + static_cast<std::uint32_t>(i * S::kQuarter));
    if (s.x + (lane >> 1) >= p.width || s.y - 1 + row >= p.height) return;
    const Wide y = rectified(fma(scale, sum, bias) + as<Wide>(own[1]) + as<Wide>(own[0]), p.slope);
    const Eight high = as<Eight>(y);
    *reinterpret_cast<uint4*>(p.out + pixel(s, row)) = words(high);
    *reinterpret_cast<uint4*>(p.out_lost + pixel(s, row)) = words(as<Eight>(y - as<Wide>(high)));
  }
  __device__ __forceinline__ void move() const {
    const int mover = warp - kMultipliers, team = mover / kDown, row = mover % kDown;
    Places at;
    places(row, at);
    const Wide bias = biases(p.bias + output()), scale = biases(p.bias + Cin + output());
#pragma unroll 1
    for (int j = team; j < min(S::kBuffers, jobs); j += S::kTeams) {
      Pixels v;
      ask(j, row, v);
      put(j, at, v);
    }
#pragma unroll 1
    for (int j = team; j < jobs; j += S::kTeams) {
      const Spot s = spot(j);
      const int later = j + S::kBuffers;  // the next job of the buffer
      Eight own[2];
      if (s.cell) {
        own[0] = load(p.in + pixel(s, row));
        own[1] = p.in_lost != nullptr ? load(p.in_lost + pixel(s, row)) : eight(make_uint4(0U, 0U, 0U, 0U));
      }
      Pixels v;
      if (later < jobs) ask(later, row, v);
      multiplied(j).wait((uses(j) + 1) * kMultipliers * 32);
      if (s.cell) take_sums(j, row, s, own, scale, bias);
      if (later < jobs) {
        __syncwarp();  // the sums of the row are read
        put(later, at, v);
      }
    }
  }
};

// The grid: the slices, then the blocks that share the units of one. Throws: with what `dead` holds to throw
// away.
template <int Cin, bool Throws>
__global__ void __launch_bounds__(kThreads, 1) layer(Params p, Dead dead) {
  extern __shared__ __align__(128) unsigned char raw[];
  if constexpr (Throws) discard(dead);
  using W = Worker<Cin>;
  const int rank = static_cast<int>(blockIdx.y), first = rank * p.each + min(rank, p.more);
  const W worker(p, raw, static_cast<int>(threadIdx.x), static_cast<int>(blockIdx.x), first,
                 p.each + (rank < p.more ? 1 : 0));
  if (threadIdx.x < 2)
    ptx::sts128(worker.base + W::S::kCounts + threadIdx.x * 16, make_uint4(0U, 0U, 0U, 0U));
  __syncthreads();  // the counts are at zero
  if (worker.warp < kMultipliers)
    worker.multiply();
  else
    worker.move();
}

// --- Weights ---

// The taps weight(output, tap, input), as halves: the slices one after the other, and in each the sixteens of
// inputs, the taps, the lanes. A lane has the operand of an mma for two tiles: its outputs lane / 4 and
// lane / 4 + 8, the inputs 2t, 2t + 1, then 2t + 8, 2t + 9, t = lane % 4.
template <int Cin, class Weight>
std::vector<std::uint32_t> pack(const Weight& weight) {
  std::vector<std::uint32_t> to;
  to.reserve(static_cast<std::size_t>(Cin / kOutputs) * Shape<Cin>::kSixteens * 9 * 32 * 4);
  const auto lanes = [&](int slice, int sixteen, int tap) {
    for (int lane = 0; lane < 32; ++lane)
      for (int word = 0; word < 4; ++word) {
        const int o = slice * kOutputs + winograd::order(word / 2 * 8 + lane / 4);
        const int c = kInputs * sixteen + lane % 4 * 2 + 8 * (word % 2);
        to.push_back(weight(o, tap, c) | weight(o, tap, c + 1) << 16U);
      }
  };
  for (int slice = 0; slice < Cin / kOutputs; ++slice)
    for (int sixteen = 0; sixteen < Shape<Cin>::kSixteens; ++sixteen)
      for (int tap = 0; tap < 9; ++tap) lanes(slice, sixteen, tap);
  return to;
}

}  // namespace kirari::gpu::cuda::residual::direct
