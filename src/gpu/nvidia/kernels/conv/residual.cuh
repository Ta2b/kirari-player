// Sections: Geometry; Points of the rows, or of the columns; Block; Weights.
//
// The residual layer of 32, 64 or 96 channels of the interpolation networks, y = PReLU(x + 3×3(x)), by
// Winograd in f16 (docs/cuda-kernels.md, "Residual layers"): F(2, 3) on the columns, F(4, 3) or F(2, 3) on
// the rows, at the points of kernels/conv/winograd.cuh. Made for small images and for many layers in a row,
// whose weights and whose launches count as much as the products.
//
// A block keeps in registers the weights of 32 outputs (a slice of the layer) for all the inputs. It takes
// the image by units of sixteen pairs of columns, one cell high; the inputs of a unit go by steps of 32
// channels. The two transforms are apart: each column is read and taken to the points of the rows once,
// whatever the number of cells that use it, and shared memory holds columns at these points. Three warps per
// scheduler multiply. Each has one point of the rows: it takes the columns there in the shape of an operand
// of the tensor cores, does their transform, then the products at the four points, and leaves two columns of
// sums instead of four points. The three also bring in the image, each for one step out of three. The fourth
// warp puts the rows of the sums together, adds the input and writes.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <type_traits>
#include <vector>

#include "gpu/nvidia/kernels/conv/residual_parts.cuh"
#include "gpu/nvidia/kernels/conv/winograd.cuh"
#include "gpu/nvidia/kernels/count.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"

namespace kirari::gpu::cuda::residual {

// --- Geometry ---

inline constexpr int kPairs = 16;           // of columns in a unit: the rows of an mma
inline constexpr int kAcross = kPairs - 1;  // cells of a unit, each between two pairs
inline constexpr int kMultipliers = 12, kMovers = 4, kWarps = kMultipliers + kMovers, kThreads = kWarps * 32;
inline constexpr int kStep = 32;                            // inputs
inline constexpr int kOutputs = 32, kTiles = kOutputs / 8;  // of a slice
inline constexpr int kPlane = kPairs * 128;  // bytes: a point of the rows, 32 channels of the pairs

// Down: the rows of a cell, 2 or 4.
template <int Cin, int Down>
struct Shape {
  static_assert(Down == 2 || Down == 4);
  static constexpr int kRows = Down + 2, kSteps = Cin / kStep;
  // The multipliers of a point share the steps of a unit, or the units if there is only one step.
  static constexpr int kSets = kMultipliers / kRows;
  static_assert(Cin % kStep == 0 && (kSteps == 1 || kSteps == kSets));

  // The buffers of a step, columns then sums in the same place. Eight kilobytes more than 48 help when three
  // steps make a unit.
  static constexpr int kBuffer = kRows * kPlane;
  static constexpr int kBuffers = kSteps == 3 ? 7 : 49152 / kBuffer;
  static constexpr int kCounts = kBuffers * kBuffer, kShared = kCounts + 96;

  // How far ahead of its products a multiplier brings the columns, in steps. A step brought too early would
  // wait for a buffer of sums that nobody finishes.
  static constexpr int kAhead = 2;
  static_assert(kAhead <= kBuffers - kSteps);
  // The columns of the first steps come during the weights, by the movers.
  static constexpr int kEarly = kSets;

  // The taps of a multiplier: by pieces of two tiles of outputs for sixteen inputs, nine times 16 bytes per
  // lane.
  static constexpr int kPieces = kStep / 16 * kTiles / 2;

  // What a mover adds the sums in. The f32 sums that make up a pixel take 9 % more time with 32 channels:
  // these layers, the last of the networks, are not those whose rounding moves the image.
  using Sum = std::conditional_t<kSteps == 1, Eight, Wide>;
};

// Where a plane keeps the piece p (eight channels) of the side e of the pair j: the eight rows an ldmatrix
// reads, like the lanes that write, are on distinct banks.
__host__ __device__ constexpr int place(int j, int e, int p) {
  return j * 128 + (((4 * e + p) ^ (j & 7)) << 4);
}

// The columns and the rows of the cells: those of the image, up to a whole cell. The strips have kAcross
// cells across; the last one has `rest`, and as many rows of cells to a unit as it holds. The images are one
// below the other, a row of zeros between two.
constexpr int cells_width(int width) {
  return (width + 1) / 2 * 2;
}
constexpr int cells_height(int height, int down) {
  return (height + down - 1) / down * down;
}
inline void cut(Params& p, int height, int width, int images, int down) {
  const int across = cells_width(width) / 2;
  p.height = height;
  p.width = width;
  p.rows = cells_height(height, down) / down;
  p.strips = across / kAcross;
  p.rest = across % kAcross;
  p.stack = p.rest == 0 ? 1 : kPairs / (p.rest + 1);
  p.of_image = p.strips * p.rows + (p.rest == 0 ? 0 : (p.rows + p.stack - 1) / p.stack);
  p.units = images * p.of_image;
  p.image_rows = cells_height(height, down) + 1;
  p.by_rows = inverse(p.rows);
  p.by_other = inverse(p.rest + 1);
  p.by_image = inverse(p.of_image);
}

// --- Points of the rows, or of the columns ---

template <class V>
__device__ __forceinline__ void to_points(const V (&e)[4], V (&d)[4]) {
  d[0] = e[0] - e[2];
  d[1] = e[1] + e[2];
  d[2] = e[2] - e[1];
  d[3] = e[1] - e[3];
}
template <class V>
__device__ __forceinline__ void to_points(const V (&e)[6], V (&d)[6]) {
  using winograd::kA, winograd::kA2, winograd::kB, winograd::kB2;
  const V t0 = fma(-kB2, e[2], e[4]), t1 = fma(-kB2, e[1], e[3]);
  const V t2 = fma(-kA2, e[2], e[4]), t3 = fma(-kA2, e[1], e[3]);
  d[0] = fma(kA2 * kB2, e[0], fma(-kA2, e[2], t0));
  d[1] = fma(kA, t1, t0);
  d[2] = fma(-kA, t1, t0);
  d[3] = fma(kB, t3, t2);
  d[4] = fma(-kB, t3, t2);
  d[5] = fma(kA2 * kB2, e[1], fma(-kA2 - kB2, e[3], e[5]));
}
// What the row of the taps counts for at the point k of the rows: numbers a half holds exactly. With four
// rows to a cell, the points ±kA and ±kB lack kNear and kFar, and the point 0 kMiddle, that to_pixels() puts
// back.
template <int Down>
__host__ __device__ constexpr float tap_weight(int k, int row) {
  if (k == 0) return row == 0 ? 1.F : 0.F;
  if (k == Down + 1) return row == 2 ? 1.F : 0.F;
  const float odd = k % 2 == 1 ? 1.F : -1.F;
  if (Down == 2) return row == 1 ? .5F * odd : .5F;
  const float x = k < 3 ? winograd::kA : winograd::kB, scale = k < 3 ? -.5F : .125F;
  return row == 0 ? scale : row == 1 ? scale * x * odd : scale * x * x;
}
template <class V>
__device__ __forceinline__ void to_pixels(const V (&m)[4], const V& bias, V (&o)[2]) {
  o[0] = m[0] + bias + m[1] + m[2];
  o[1] = m[1] + bias - m[2] - m[3];
}
template <class V>
__device__ __forceinline__ void to_pixels(const V (&m)[6], const V& bias, V (&o)[4]) {
  using winograd::kA, winograd::kA2, winograd::kB, winograd::kB2;
  constexpr float kNear = 1.F / (kA2 * (kB2 - kA2)), kFar = 4.F / (kB2 * (kB2 - kA2)),
                  kMiddle = 1.F / (kA2 * kB2);
  const V s1 = m[1] + m[2], d1 = m[1] - m[2], s2 = m[3] + m[4], d2 = m[3] - m[4];
  o[0] = fma(kFar, s2, fma(kNear, s1, fma(kMiddle, m[0], bias)));
  o[1] = fma(kFar * kB, d2, fma(kNear * kA, d1, bias));
  o[2] = fma(kFar * kB2, s2, fma(kNear * kA2, s1, bias));
  o[3] = fma(kFar * kB * kB2, d2, fma(kNear * kA * kA2, d1, m[5] + bias));
}

// --- Block ---

// Several: images to a launch. They are small: the instructions that this takes would show in the time of the
// networks that have only one.
template <int Cin, int Down, bool Several = false>
struct Worker {
  using S = Shape<Cin, Down>;
  using Sum = typename S::Sum;
  static constexpr int kPixel = Cin * 2, kRows = S::kRows, kSteps = S::kSteps;

  const Params& p;
  const std::uint32_t base;
  const int warp, lane, slice, first, units;

  __device__ __forceinline__ Worker(const Params& params, unsigned char* raw, int thread, int of, int from,
                                    int count)
      : p(params),
        base(ptx::smem_u32(raw)),
        warp(thread >> 5),
        lane(thread & 31),
        slice(of),
        first(from),
        units(count) {}

  // The steps of a block follow each other from unit to unit; the step t has the buffer t % kBuffers for the
  // time uses(t).
  __device__ __forceinline__ static unsigned slot(int t) { return static_cast<unsigned>(t) % S::kBuffers; }
  __device__ __forceinline__ static int uses(int t) {
    return static_cast<int>(static_cast<unsigned>(t) / S::kBuffers);
  }
  __device__ __forceinline__ std::uint32_t buffer(int t) const {
    return base + slot(t) * static_cast<unsigned>(S::kBuffer);
  }
  // The columns are at the points of the rows; the sums are there; the buffer is free.
  __device__ __forceinline__ Count turned(int t) const { return Count(base + S::kCounts + slot(t) * 4); }
  __device__ __forceinline__ Count multiplied(int t) const {
    return Count(base + S::kCounts + 32 + slot(t) * 4);
  }
  __device__ __forceinline__ Count freed(int t) const { return Count(base + S::kCounts + 64 + slot(t) * 4); }

  // --- Weights ---
  //
  // Each multiplier makes its own from the taps, that L1 shares between those of a set.

  using Held = uint2[kStep / 16][kTiles][4];
  struct Rows {
    __half2 of[3];
  };
  __device__ __forceinline__ static Rows rows_at(int k) {
    Rows r;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      float v = tap_weight<Down>(0, i);
#pragma unroll
      for (int j = 1; j < kRows; ++j) v = k == j ? tap_weight<Down>(j, i) : v;
      r.of[i] = __float2half2_rn(v);
    }
    return r;
  }
  // The four points of the columns, for two inputs of an output.
  __device__ __forceinline__ static void points(const std::uint32_t (&tap)[9], const Rows& r,
                                                std::uint32_t (&to)[4]) {
    __half2 v[3];
#pragma unroll
    for (int x = 0; x < 3; ++x)
      v[x] = __hfma2(r.of[2], as_half2(tap[6 + x]),
                     __hfma2(r.of[1], as_half2(tap[3 + x]), __hmul2(r.of[0], as_half2(tap[x]))));
    const __half2 half = __float2half2_rn(.5F), even = __hfma2(half, v[2], __hmul2(half, v[0]));
    to[0] = as_word(v[0]);
    to[1] = as_word(__hfma2(half, v[1], even));
    to[2] = as_word(__hfma2(__hneg2(half), v[1], even));
    to[3] = as_word(v[2]);
  }
  // Few: two pieces at most are on their way, for a kernel whose registers hold no more.
  template <bool Few = resident::kTuring>
  __device__ __forceinline__ void weights(Held& b) const {
    const int set = kSteps == 1 ? 0 : warp / kRows;
    const Rows r = rows_at(warp % kRows);
    const uint4* const from = p.w + ((slice * kSteps + set) * (S::kPieces * 9 * 32) + lane);
    unsigned made[S::kPieces] = {};
#pragma unroll
    for (int piece = 0; piece < S::kPieces; ++piece) {
      const unsigned after = Few && piece >= 2 ? made[piece >= 2 ? piece - 2 : 0] & p.zero : 0U;
      std::uint32_t tap[4][9];
#pragma unroll
      for (int i = 0; i < 9; ++i) {
        const uint4 v = __ldg(from + (piece * 9 + i) * 32 + after);
        tap[0][i] = v.x;
        tap[1][i] = v.y;
        tap[2][i] = v.z;
        tap[3][i] = v.w;
      }
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        uint2(&to)[4] = b[piece / (kTiles / 2)][piece % (kTiles / 2) * 2 + nt];
        std::uint32_t low[4], high[4];
        points(tap[2 * nt], r, low);
        points(tap[2 * nt + 1], r, high);
#pragma unroll
        for (int x = 0; x < 4; ++x) to[x] = {low[x], high[x]};
        made[piece] ^= low[2] ^ high[2];
      }
    }
  }

  // --- Image ---
  //
  // A lane has eight channels of a side of a pair of columns: the warps that bring a step in, or take sums
  // out, are four.

  struct Spot {
    int x, y;    // of the cell, on this side: the first pixel
    int before;  // the rows of the images before its own
    bool live;   // false: no cell to write there
  };
  using Column = Eight[kRows];
  __device__ __forceinline__ int pair() const { return (warp & 3) + 4 * (lane >> 3); }
  __device__ __forceinline__ int side() const { return lane >> 2 & 1; }
  __device__ __forceinline__ int piece() const { return lane & 3; }
  __device__ __forceinline__ std::uint32_t line() const {
    return static_cast<std::uint32_t>(place(pair(), side(), piece()));
  }
  __device__ __forceinline__ Spot spot(int u) const {
    const int image = Several ? over(first + u, p.by_image) : 0, unit = first + u - image * p.of_image,
              strip = over(unit, p.by_rows), down = unit - strip * p.rows, j = pair();
    // The pairs of the last strip go over several rows of cells.
    const bool last = strip >= p.strips;
    const int across = last ? p.rest : kAcross, stack = last ? p.stack : 1,
              up = last ? over(j, p.by_other) : 0;
    const int col = j - up * (across + 1), row = down * stack + up;
    return {strip * (2 * kAcross) + 2 * col + side(), min(row, p.rows - 1) * Down, image * p.image_rows,
            col < across && up < stack && row < p.rows};
  }
  // The rows of the lane's column in the step t, from the one above the cell.
  __device__ __forceinline__ void ask(int t, Column& e) const {
    const int u = static_cast<int>(static_cast<unsigned>(t) / kSteps), h = t - u * kSteps;
    const Spot at = spot(u);
    const char* row = p.in + (static_cast<long>(at.before + at.y - 1) * p.row +
                              ((at.x - 1) * kPixel + h * kStep * 2 + piece() * 16));
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      e[r] = load(row);
      row += p.row;
    }
  }
  __device__ __forceinline__ void put(int t, const Column& e, int seen, std::uint32_t line) const {
    freed(t).wait(uses(t) * (kMovers * 32), seen);
    const std::uint32_t to = buffer(t) + line;
    Column d;
    to_points(e, d);
#pragma unroll
    for (int k = 0; k < kRows; ++k) ptx::sts128(to + static_cast<unsigned>(k * kPlane), words(d[k]));
    turned(t).done();
  }

  // --- Multipliers ---
  //
  // A set has the steps set, set + kSets...: always the same inputs, or the units in turn if they have only
  // one step.

  __device__ __forceinline__ void multiply() const {
    const int row = warp % kRows, set = warp / kRows, r = lane & 15, half = lane >> 4;
    const std::uint32_t mine = line();
    Held b;
    weights(b);
    const auto left = static_cast<std::uint32_t>(row * kPlane + place(r, 0, half));
    const auto right = static_cast<std::uint32_t>(row * kPlane + place((r + 1) & 15, 0, half));
    // The outputs of an mma's lane: the cells lane / 4 and lane / 4 + 8.
    const auto to =
        static_cast<std::uint32_t>(row * kPlane + place(lane >> 2, 0, (lane & 3) >> 1) + ((lane & 1) << 3));
    constexpr int kTeams = kMultipliers / 4;
    const int steps = units * kSteps;
    int next = S::kEarly + warp / 4;  // the step whose columns it brings
    const auto bring = [&](int until) {
#pragma unroll 1
      for (; next < min(until, steps); next += kTeams) {
        const int seen = freed(next).look();
        Column e;
        ask(next, e);
        put(next, e, seen, mine);
      }
    };
    int seen = 0;  // of the columns of the next step
#pragma unroll 1
    for (int step = set; step < steps; step += S::kSets) {
      std::uint32_t sum[4][kTiles][2];
#pragma unroll
      for (int x = 0; x < 4; ++x)
#pragma unroll
        for (int nt = 0; nt < kTiles; ++nt) sum[x][nt][0] = sum[x][nt][1] = 0U;
      bring(step + S::kAhead + 1);
      turned(step).wait((uses(step) + 1) * kMovers * 32, seen);
      const std::uint32_t v = buffer(step);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        Four a[4][2];
        const std::uint32_t other = static_cast<std::uint32_t>(i) << 5U;  // the pieces 2 and 3
        read(a[0], (v + left) ^ other);
        read(a[1], (v + left) ^ other ^ 64U);
        read(a[2], (v + right) ^ other);
        read(a[3], (v + right) ^ other ^ 64U);
        if (i == 1) seen = turned(step + S::kSets).look();
        products(sum, a, b[i]);
      }
      leave_sums(sum, v + to);
      multiplied(step).done();
    }
    bring(steps);
  }
  __device__ __forceinline__ static void read(Four (&a)[2], std::uint32_t at) {
    std::uint32_t v[4];
    ptx::ldmatrix4(v, at);
    a[0] = {as_half2(v[0]), as_half2(v[1])};
    a[1] = {as_half2(v[2]), as_half2(v[3])};
  }
  // Sixteen inputs at the four points of the columns.
  __device__ __forceinline__ static void products(std::uint32_t (&sum)[4][kTiles][2], const Four (&c)[4][2],
                                                  const uint2 (&b)[kTiles][4]) {
    Four d[4][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const Four e[4] = {c[0][i], c[1][i], c[2][i], c[3][i]};
      Four o[4];
      to_points(e, o);
#pragma unroll
      for (int x = 0; x < 4; ++x) d[x][i] = o[x];
    }
#pragma unroll
    for (int x = 0; x < 4; ++x) {
      const std::uint32_t a[4] = {as_word(d[x][0].a), as_word(d[x][0].b), as_word(d[x][1].a),
                                  as_word(d[x][1].b)};
#pragma unroll
      for (int nt = 0; nt < kTiles; ++nt) ptx::mma_f16(sum[x][nt], a, b[nt][x].x, b[nt][x].y);
    }
  }
  // Two columns of the cells, for four channels of each sixteen outputs, at `to`.
  __device__ __forceinline__ static void leave_sums(const std::uint32_t (&sum)[4][kTiles][2],
                                                    std::uint32_t to) {
#pragma unroll
    for (int np = 0; np < kTiles / 2; ++np)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        Four q[4];
#pragma unroll
        for (int x = 0; x < 4; ++x) q[x] = {as_half2(sum[x][2 * np][i]), as_half2(sum[x][2 * np + 1][i])};
        const std::uint32_t at =
            (to ^ static_cast<std::uint32_t>(np << 5)) + static_cast<std::uint32_t>(i * 8 * 128);
        sts64(at, q[0] + q[1] + q[2]);
        sts64(at ^ 64U, q[1] - q[2] - q[3]);
      }
  }

  // --- Movers ---
  //
  // They bring the columns of the first steps during the weights, then take the outputs away.

  using Own = Eight[Down];  // the pixels a lane's outputs are added to
  __device__ __forceinline__ int output() const { return slice * kOutputs + piece() * 8; }
  __device__ __forceinline__ void ask_own(Own& own, const Spot& at) const {
    const char* row = p.in + (static_cast<long>(at.before + at.y) * p.row + (at.x * kPixel + output() * 2));
#pragma unroll
    for (int k = 0; k < Down; ++k) {
      own[k] = load(row);
      row += p.row;
    }
  }
  // The sums of a unit, over the inputs.
  __device__ __forceinline__ void take_sums(int u, std::uint32_t line, Sum (&m)[kRows]) const {
#pragma unroll
    for (int h = 0; h < kSteps; ++h) {
      const int t = u * kSteps + h;
      multiplied(t).wait((uses(t) + 1) * kRows * 32);
      const std::uint32_t from = buffer(t) + line;
#pragma unroll
      for (int k = 0; k < kRows; ++k) {
        const Sum q = as<Sum>(eight(ptx::lds128(from + static_cast<unsigned>(k * kPlane))));
        m[k] = h == 0 ? q : m[k] + q;
      }
      freed(t).done();
    }
  }
  // The cells that go past the image have zeros there.
  __device__ __forceinline__ void trim(Own& o, int x, int y) const {
    const Four none{__float2half2_rn(0.F), __float2half2_rn(0.F)};
#pragma unroll
    for (int k = 0; k < Down; ++k)
      if (x >= p.width || y + k >= p.height) o[k] = {none, none};
  }
  __device__ __forceinline__ void write(const Own& o, const Spot& at) const {
    char* to = p.out + (static_cast<long>(at.before + at.y) * p.row + (at.x * kPixel + output() * 2));
#pragma unroll
    for (int k = 0; k < Down; ++k) {
      *reinterpret_cast<uint4*>(to) = words(o[k]);
      to += p.row;
    }
  }
  __device__ __forceinline__ void move() const {
    const std::uint32_t mine = line();
    const int steps = units * kSteps;
    Column early[S::kEarly];
#pragma unroll
    for (int t = 0; t < S::kEarly; ++t)
      if (t < steps) ask(t, early[t]);
    Spot at = spot(0);
    Own own;
    ask_own(own, at);
    const Sum constant = as<Sum>(biases(p.bias + output()));
#pragma unroll
    for (int t = 0; t < S::kEarly; ++t)
      if (t < steps) put(t, early[t], 0, mine);
#pragma unroll 1
    for (int u = 0; u < units; ++u) {
      Sum m[kRows], sum[Down];
      take_sums(u, mine, m);
      to_pixels(m, constant, sum);
      Own o;
#pragma unroll
      for (int k = 0; k < Down; ++k) o[k] = as<Eight>(rectified(sum[k] + as<Sum>(own[k]), p.slope));
      const Spot now = at;
      if (u + 1 < units) {
        at = spot(u + 1);
        ask_own(own, at);
      }
      if (!now.live) continue;
      if (now.x >= p.width || now.y + Down > p.height) trim(o, now.x, now.y);
      write(o, now);
    }
  }
};

// The grid: the slices, then the blocks that share the units of one. Throws: with what `dead` holds to throw
// away.
template <int Cin, int Down, bool Several, bool Throws>
__global__ void __launch_bounds__(kThreads, 1) layer(Params p, Dead dead) {
  extern __shared__ __align__(128) unsigned char raw[];
  if constexpr (Throws) discard(dead);
  using W = Worker<Cin, Down, Several>;
  const int rank = static_cast<int>(blockIdx.y), first = rank * p.each + min(rank, p.more);
  const W worker(p, raw, static_cast<int>(threadIdx.x), static_cast<int>(blockIdx.x), first,
                 p.each + (rank < p.more ? 1 : 0));
  if (threadIdx.x < 6)
    ptx::sts128(worker.base + W::S::kCounts + threadIdx.x * 16, make_uint4(0U, 0U, 0U, 0U));
  __syncthreads();  // the counts are at zero
  if (worker.warp < kMultipliers)
    worker.multiply();
  else
    worker.move();
}

// --- Weights ---

// The taps weight(output, tap, input), as halves: the slices one after the other, and in each the sets, the
// pieces, the taps, the lanes. A lane has two words of a tile, the operand of an mma: for its output lane /
// 4, the inputs 2t, 2t + 1, then 2t + 8, 2t + 9, t = lane % 4.
template <int Cin, int Down, class Weight>
std::vector<std::uint32_t> pack(const Weight& weight) {
  using S = Shape<Cin, Down>;
  std::vector<std::uint32_t> to;
  to.reserve(static_cast<std::size_t>(Cin / kOutputs) * S::kSteps * S::kPieces * 9 * 32 * 4);
  const auto lanes = [&](int slice, int step, int piece, int tap) {
    const int sixteen = 2 * step + piece / (kTiles / 2), pair = piece % (kTiles / 2);
    for (int lane = 0; lane < 32; ++lane)
      for (int word = 0; word < 4; ++word) {
        const int o = slice * kOutputs + pair * 16 + winograd::order(word / 2 * 8 + lane / 4);
        const int c = 16 * sixteen + lane % 4 * 2 + 8 * (word % 2);
        to.push_back(weight(o, tap, c) | weight(o, tap, c + 1) << 16U);
      }
  };
  for (int slice = 0; slice < Cin / kOutputs; ++slice)
    for (int step = 0; step < S::kSteps; ++step)
      for (int piece = 0; piece < S::kPieces; ++piece)
        for (int tap = 0; tap < 9; ++tap) lanes(slice, step, piece, tap);
  return to;
}

}  // namespace kirari::gpu::cuda::residual
