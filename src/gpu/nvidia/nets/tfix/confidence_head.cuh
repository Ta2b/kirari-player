// Sections: Geometry; Buffers; Multipliers; Movers; Weights.
//
// The three layers of TemporalFix's confidence head in one launch (docs/temporalfix.md), for the six supports
// in a band of columns (bands.h): the two first by Winograd, F(4, 3) on the rows and F(2, 3) on the columns,
// with the weights of both in the registers of the block (kernels/conv/residual.cuh, whose points and shapes
// they take), the third as it is. All the sums in f16.
//
// A block goes down strips of 32 columns, 26 its own, four rows of an image a step. Six warps multiply for
// each of the two first layers; four move the pixels. At its step t, a mover takes the sums t of the first
// layer and gives them to the second one, with four more rows of the input to the first, kAhead steps early;
// it takes the sums t - kLag of the second, whose pixels it leaves in its next step, and the outputs. The
// third layer is made by the first multipliers, on the pixels that a mover left kAhead steps before. So one
// pair of counts per layer is enough: the columns are there, the sums are there.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cuda_fp16.h>
#include <vector>

#include "gpu/nvidia/kernels/conv/residual.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/nets/tfix/confidence.h"

namespace kirari::gpu::cuda::tfix::head {

using resident::as_half2;
using resident::as_word;
using resident::sts64;
using resident::within;
using residual::Count;
using residual::Eight;
using residual::eight;
using residual::Four;
using residual::inverse;
using residual::kPlane;
using residual::load;
using residual::over;
using residual::place;
using residual::words;
using Solo = residual::Worker<32, 4>;  // whose weights and products serve both layers

// --- Geometry ---

inline constexpr int kPoints = 6;  // of the rows of a cell
inline constexpr int kMultipliers = 2 * kPoints, kMovers = 4, kThreads = (kMultipliers + kMovers) * 32;
inline constexpr int kUseful = kHeadStrip;  // columns of a strip, out of 32: each layer loses two
static_assert(kUseful + 2 * kHeadAround == 32);
inline constexpr int kSupports = kernels::kTfixSupports;
// How early the columns of the first layer come, and how late the sums of the second one are taken, in steps.
// Deeper buffers change nothing, and these fill the shared memory of an RTX 20.
inline constexpr int kAhead = 2, kLag = 1;
// From the columns of the second layer to its pixels, then to the outputs.
inline constexpr int kStage = kLag + 1, kDepth = kAhead + kStage;

inline constexpr int kFirst = kAhead, kSecond = kLag + 1, kThird = kAhead;  // buffers of each layer
inline constexpr int kBuffer = kPoints * kPlane;  // columns at the points, then sums
inline constexpr int kPixels = 4 * kPlane;        // the outputs of the second layer, four rows
inline constexpr int kPixelsAt = (kFirst + kSecond) * kBuffer;
inline constexpr int kShared = kPixelsAt + kThird * kPixels;
static_assert(kShared == 65536);
// The last four columns of the pixels are not used: in each plane, half of a line of 128 bytes out of four,
// from this one on. The sums of the third layer stand there, one plane per column of its taps; in the fourth
// plane, those of the first buffer, the counts. The last of the warps that multiply reads them with its other
// columns, whether they are written or not: these products are not kept.
inline constexpr int kHole = 3 * 128 + 64;
inline constexpr int kCounts = kPixelsAt + 3 * kPlane + kHole;

struct Params {
  Planes in;
  char* out = nullptr;                 // a half per point, the mask added
  long row2 = 0, next2 = 0;            // bytes from a row to the next, from a support to the next
  const uint4* w = nullptr;            // the two first layers, one after the other
  const uint2* last = nullptr;         // pack_last()
  const char* bias = nullptr;          // halves: kCases of 32 per support, then the 32 of the second layer
  float slope = 1.F, last_bias = 0.F;  // slope: at most 1
  int height = 0, width = 0;
  int first = 0;                                       // the strip of the image that a support begins with
  int strips = 0, steps = 0;                           // of a support; of a strip
  int each = 0, more = 0;                              // steps of a block; the first `more` have another one
  int full = 0;                                        // the last step whose four new rows are in the image
  unsigned by_steps = 0, by_strip = 0, by_strips = 0;  // inverse() of steps, steps + 1 and strips
  unsigned zero = 0;  // always: the compiler does not know it, which keeps some instructions in order
};
// Returns how many blocks have something to do.
inline int cut(Params& p, int blocks) {
  p.steps = (p.height + 5) / 4;
  p.full = (p.height - 5) / 4;
  const int all = kSupports * p.strips * p.steps;
  blocks = std::min(blocks, all);
  p.each = all / blocks;
  p.more = all % blocks;
  p.by_steps = inverse(p.steps);
  p.by_strip = inverse(p.steps + 1);
  p.by_strips = inverse(p.strips);
  return blocks;
}

// The biases of the first layer hold what the time of the support adds, one channel of the same value
// everywhere. Outside the image it is zero, as the rest: three cases for the rows, three for the columns, the
// first, the ones inside, the last.
inline constexpr int kCases = 9;
__host__ __device__ constexpr int bias_at(int support, int row, int column) {
  return ((support * 3 + row) * 3 + column) * 32;
}

struct Worker {
  const Params& p;
  const std::uint32_t base;
  const int warp, lane;
  // A strip begins one step above the image, and a block as many above its first rows as the layers need.
  int strip0, step0, start;
  int first, steps;  // steps in its first strip; in all

  __device__ __forceinline__ Worker(const Params& params, unsigned char* raw, int thread, int from, int count)
      : p(params), base(ptx::smem_u32(raw)), warp(thread >> 5), lane(thread & 31) {
    strip0 = over(from, p.by_steps);
    step0 = from - strip0 * p.steps;
    start = max(step0 - 2, -1);
    const int here = min(count, p.steps - step0), rest = count - here;
    first = here + (step0 - start);
    steps = first + rest + (rest == 0 ? 0 : over(rest + p.steps - 1, p.by_steps));
  }

  // --- Buffers ---

  template <int Layer>
  static constexpr int kSlots = Layer == 0 ? kFirst : kSecond;
  template <int Layer>
  __device__ __forceinline__ static unsigned slot(int t) {
    return static_cast<unsigned>(t) % static_cast<unsigned>(kSlots<Layer>);
  }
  template <int Layer>
  __device__ __forceinline__ static int uses(int t) {
    return static_cast<int>(static_cast<unsigned>(t) / static_cast<unsigned>(kSlots<Layer>));
  }
  template <int Layer>
  __device__ __forceinline__ std::uint32_t buffer(int t) const {
    return base + (slot<Layer>(t) + (Layer == 0 ? 0 : kFirst)) * static_cast<unsigned>(kBuffer);
  }
  // The columns of the step t are at the points of the rows; its sums are there.
  template <int Layer>
  __device__ __forceinline__ Count turned(int t) const {
    return Count(base + kCounts + static_cast<unsigned>(Layer * 32) + slot<Layer>(t) * 4);
  }
  template <int Layer>
  __device__ __forceinline__ Count multiplied(int t) const {
    return Count(base + kCounts + static_cast<unsigned>(Layer * 32 + 16) + slot<Layer>(t) * 4);
  }
  template <int Layer>
  __device__ __forceinline__ static int all_sums(int t) {
    return (uses<Layer>(t) + 1) * (kPoints * 32);
  }
  // The pixels that a mover leaves in its step t. The sums over them come back in its step t + kAhead, in the
  // same buffer.
  __device__ __forceinline__ std::uint32_t pixels(int t) const {
    return base + kPixelsAt +
           static_cast<unsigned>(t) % static_cast<unsigned>(kThird) * static_cast<unsigned>(kPixels);
  }
  // Those of a column of outputs, four rows, over one of the three columns of taps.
  __device__ __forceinline__ static std::uint32_t sums_at(int tap, int column) {
    return static_cast<std::uint32_t>(tap * kPlane + (column >> 3) * 512 + kHole + (column & 7) * 8);
  }

  // --- Multipliers ---

  // Of the third layer: the tiles, sixteen inputs.
  struct Last {
    uint2 of[2][2];
  };

  template <int Layer>
  __device__ __forceinline__ void multiply() const {
    const int row = warp % kPoints;
    residual::Params q;
    q.w = p.w;
    q.zero = p.zero;
    Solo::Held b;
    Solo(q, nullptr, row * 32 + lane, Layer, 0, 0).weights<true>(b);
    Last last;
    if constexpr (Layer == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) last.of[i / 2][i % 2] = __ldg(p.last + i * 32 + lane);
    }
    const int r = lane & 15, half = lane >> 4;
    const auto left = static_cast<std::uint32_t>(row * kPlane + place(r, 0, half));
    const auto right = static_cast<std::uint32_t>(row * kPlane + place((r + 1) & 15, 0, half));
    const auto to =
        static_cast<std::uint32_t>(row * kPlane + place(lane >> 2, 0, (lane & 3) >> 1) + ((lane & 1) << 3));
    // The third layer, by the four first warps: each has eight columns, those of a mover.
    const bool third = Layer == 0 && warp < kMovers;
    const int tap = lane & 3, column = 8 * warp + (lane >> 2) - tap;
    const bool kept = tap < 3 && within(column, kUseful);
    const std::uint32_t mine = sums_at(tap, column);
    const auto from = static_cast<std::uint32_t>((lane >> 3 & 1) * kPlane + (warp + 4 * (lane >> 4)) * 128 +
                                                 (lane & 7) * 16);
    __half2 pending = __float2half2_rn(0.F);
    int seen = 0;
#pragma unroll 1
    for (int t = 0; t < (Layer == 0 ? steps + kDepth : steps); ++t) {
      turned<Layer>(t).wait((uses<Layer>(t) + 1) * kMovers * 32, seen);
      seen = 0;
      if (Layer == 1 || t < steps) {
        std::uint32_t sum[4][4][2];
        clear(sum);
        const std::uint32_t v = buffer<Layer>(t);
        sixteen(sum, v + left, v + right, b[0]);
        seen = turned<Layer>(t + 1).look();
        if constexpr (Layer == 0)
          eight_more(sum, (v + left) ^ 32U, (v + right) ^ 32U, b[1]);
        else
          sixteen(sum, (v + left) ^ 32U, (v + right) ^ 32U, b[1]);
        Solo::leave_sums(sum, v + to);
      }
      if constexpr (Layer == 0)
        if (third && t >= kDepth) {
          std::uint32_t sum[2][2][2], out[2];
          products(pixels(t) + from, last, sum);
          by_rows(sum, pending, out);
          if (kept) sts64(pixels(t) + mine, out[0], out[1]);
        }
      multiplied<Layer>(t).done();
    }
  }
  __device__ __forceinline__ static void clear(std::uint32_t (&sum)[4][4][2]) {
#pragma unroll
    for (int x = 0; x < 4; ++x)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) sum[x][nt][0] = sum[x][nt][1] = 0U;
  }
  __device__ __forceinline__ static void sixteen(std::uint32_t (&sum)[4][4][2], std::uint32_t left,
                                                 std::uint32_t right, const uint2 (&b)[4][4]) {
    Four a[4][2];
    Solo::read(a[0], left);
    Solo::read(a[1], left ^ 64U);
    Solo::read(a[2], right);
    Solo::read(a[3], right ^ 64U);
    Solo::products(sum, a, b);
  }
  // The inputs 16 to 23 of the first layer, its last ones.
  __device__ __forceinline__ static void eight_more(std::uint32_t (&sum)[4][4][2], std::uint32_t left,
                                                    std::uint32_t right, const uint2 (&b)[4][4]) {
    const std::uint32_t at[4] = {left, left ^ 64U, right, right ^ 64U};
    Four c[4], d[4];
#pragma unroll
    for (int x = 0; x < 4; ++x) {
      std::uint32_t v[2];
      ptx::ldmatrix2(v, at[x]);
      c[x] = {as_half2(v[0]), as_half2(v[1])};
    }
    residual::to_points(c, d);
#pragma unroll
    for (int x = 0; x < 4; ++x) {
      const std::uint32_t a[2] = {as_word(d[x].a), as_word(d[x].b)};
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) ptx::mma_f16(sum[x][nt], a, b[nt][x].x);
    }
  }
  // The third layer over eight columns and four rows. The columns of an mma are taps: those of the first two
  // rows in a tile, those of the third in the other.
  __device__ __forceinline__ static void products(std::uint32_t from, const Last& last,
                                                  std::uint32_t (&sum)[2][2][2]) {
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) sum[m][nt][0] = sum[m][nt][1] = 0U;
    }
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        std::uint32_t a[4];
        ptx::ldmatrix4(a, from + static_cast<unsigned>(m * 2 * kPlane + i * 1024));
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) ptx::mma_f16(sum[m][nt], a, last.of[nt][i].x, last.of[nt][i].y);
      }
  }
  // The four rows whose three rows of taps are there, for the column of taps of a lane; pending: what the
  // step before had of the first two.
  __device__ __forceinline__ static void by_rows(const std::uint32_t (&sum)[2][2][2], __half2& pending,
                                                 std::uint32_t (&to)[2]) {
    const auto lows = [](std::uint32_t a, std::uint32_t b) { return as_half2(__byte_perm(a, b, 0x5410)); };
    const auto highs = [](std::uint32_t a, std::uint32_t b) { return as_half2(__byte_perm(a, b, 0x7632)); };
    const std::uint32_t (&a)[2] = sum[0][0], (&b)[2] = sum[1][0], (&c)[2] = sum[0][1], (&d)[2] = sum[1][1];
    to[0] = as_word(__hadd2(__hadd2(pending, lows(c[0], c[1])), as_half2(a[0] & 0xffff0000U)));
    to[1] = as_word(__hadd2(__hadd2(lows(a[0], a[1]), highs(a[1], b[0])), lows(d[0], d[1])));
    pending = __hadd2(lows(b[0], b[1]), as_half2(b[1] >> 16U));
  }

  // --- Movers ---

  using Quad = Eight[4];
  using Six = Eight[6];
  // What a layer adds to the sums of a lane, and its slope. Outside the image the outputs are zeros: the bias
  // takes them all far below zero, where the slope is zero.
  struct Act {
    Eight bias;
    __half2 slope;
    int strip;  // it is for this one
  };
  struct State {
    Eight above[2], between[2];  // the last two rows of the inputs, and of the outputs of the first layer
    Quad next;                   // the rows asked
    std::uint32_t flow[4];       // and the flow across, of the same rows
    Six sums;                    // of the second layer
    std::uint32_t mask;          // of the next outputs
    Act act[2];
    int seen;  // of the sums of the first layer
  };
  // Eight channels of a column for a lane; or, for the outputs, a point.
  struct Lane {
    int mover, lane;
    std::uint32_t line;    // of its columns at the points
    std::uint32_t pixels;  // of its pixels for the third layer
    std::uint32_t sums;    // of its output, for the first column of taps
    unsigned with_flow;    // the first eight channels lack one, which the flow brings
    __device__ __forceinline__ Lane(int warp, int of)
        : mover(warp & 3),
          lane(of),
          line(static_cast<std::uint32_t>(place(column() >> 1, column() & 1, piece()))),
          pixels(static_cast<std::uint32_t>((mover + 4 * piece()) * 128 + (lane >> 2) * 16)),
          sums(sums_at(0, output()) + static_cast<unsigned>(mover * 2)),
          with_flow(piece() == 0 ? 0x5410U : 0x3210U) {}
    __device__ __forceinline__ int piece() const { return lane & 3; }
    __device__ __forceinline__ int column() const { return 8 * mover + (lane >> 2); }
    // Whether its pixels have a place.
    __device__ __forceinline__ bool used() const { return column() < kUseful + 2; }
    // The column of its output, brought back among the useful ones.
    __device__ __forceinline__ int output() const { return min(lane, kUseful - 1); }
  };

  // Where the step i is.
  struct Spot {
    int strip, step;
  };
  __device__ __forceinline__ Spot spot(int i) const {
    if (i < first) return {strip0, start + i};
    const int later = i - first, strip = over(later, p.by_strip);
    return {strip0 + 1 + strip, later - strip * (p.steps + 1) - 1};
  }
  __device__ __forceinline__ int support(int strip) const { return over(strip, p.by_strips); }
  __device__ __forceinline__ int left(int strip) const {
    return (p.first + strip - support(strip) * p.strips) * kUseful - kHeadAround;
  }

  // Where a lane reads and writes.
  struct Course {
    const char *in, *flow, *mask;
    char* out;
    bool live;
  };
  // The point (x, y) of the support k in the planes of sixteen bytes of the band.
  __device__ __forceinline__ long point(long k, long y, long x) const {
    return k * p.in.next16 + y * p.in.row16 + (x - p.in.left) * 16;
  }
  // From a row to the next, where a lane reads its channels.
  __device__ __forceinline__ long row(const Lane& me) const {
    return me.piece() == 0 ? p.in.centre_row : p.in.row16;
  }
  __device__ __forceinline__ void place_in(int i, Course& c, const Lane& me) const {
    const Spot at = spot(i);
    const int y = 4 * at.step + 1, x = min(max(left(at.strip) + me.column(), -1), p.width);
    const long from = point(support(at.strip), y, x);
    c.in = me.piece() == 0 ? p.in.centre + (y * p.in.centre_row + (x + 1) * 16)
                           : (me.piece() == 1 ? p.in.moved : p.in.apart) + from;
    c.flow = p.in.tail + from / 4;
  }
  __device__ __forceinline__ void place_mask(int i, Course& c, const Lane& me) const {
    const Spot at = spot(i);
    c.mask = p.in.tail + point(support(at.strip), min(max(4 * at.step - 2 + me.mover, 0), p.height - 1),
                               min(left(at.strip) + 3 + me.output(), p.width - 1)) /
                             4;
  }
  __device__ __forceinline__ void place_out(int i, Course& c, const Lane& me) const {
    const Spot at = spot(i);
    const long k = support(at.strip), y = 4 * at.step - 2 + me.mover, x = left(at.strip) + 3 + lane;
    c.out = p.out + k * p.next2 + y * p.row2 + x * 2;
    c.live = lane < kUseful && x < p.width;
  }

  // The four rows of the step i. Calm: all in the image, and the next ones follow.
  template <bool Calm>
  __device__ __forceinline__ void ask(int i, State& z, Course& c, const Lane& me) const {
    if constexpr (!Calm) {
      place_in(min(i, steps - 1), c, me);
      place_mask(min(max(i - kAhead - kDepth, 0), steps - 1), c, me);
      const int y = 4 * spot(min(i, steps - 1)).step + 1;
      if (y < 0 || y + 4 > p.height) {
        ask_some(y, z, c, me);
        return;
      }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      z.next[k] = load(c.in + k * row(me));
      z.flow[k] = __ldg(reinterpret_cast<const std::uint32_t*>(c.flow + k * (p.in.row16 / 4)));
    }
    z.mask = __ldg(reinterpret_cast<const std::uint32_t*>(c.mask));
    if constexpr (Calm) {
      c.in += 4 * row(me);
      c.flow += p.in.row16;
      c.mask += p.in.row16;
    }
  }
  // The rows from y, zeros for those outside the image.
  __device__ __forceinline__ void ask_some(int y, State& z, const Course& c, const Lane& me) const {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const long from = min(max(y + k, 0), p.height - 1) - y;
      const unsigned keep = within(y + k, p.height) ? ~0U : 0U;
      const uint4 v = __ldg(reinterpret_cast<const uint4*>(c.in + from * row(me)));
      z.next[k] = eight(make_uint4(v.x & keep, v.y & keep, v.z & keep, v.w & keep));
      z.flow[k] = __ldg(reinterpret_cast<const std::uint32_t*>(c.flow + from * (p.in.row16 / 4))) & keep;
    }
    z.mask = __ldg(reinterpret_cast<const std::uint32_t*>(c.mask));
  }
  __device__ __forceinline__ static void add_flow(State& z, const Lane& me) {
#pragma unroll
    for (int k = 0; k < 4; ++k)
      z.next[k].a.b = as_half2(__byte_perm(as_word(z.next[k].a.b), z.flow[k], me.with_flow));
  }

  // The same bits in other registers: those that the next loads go to are free, or not before `after` is
  // made.
  __device__ __forceinline__ static Eight moved(const Eight& v, unsigned by) {
    const uint4 w = words(v);
    return eight(make_uint4(w.x + by, w.y + by, w.z + by, w.w + by));
  }
  // Four rows to the points, with the two of the step before.
  template <int Layer>
  __device__ __forceinline__ void put(int t, Eight (&kept)[2], const Quad& e, const Lane& me) const {
    const Six v = {kept[0], kept[1], e[0], e[1], e[2], e[3]};
    Six d;
    residual::to_points(v, d);
    kept[0] = Layer == 0 ? moved(e[2], p.zero) : e[2];
    kept[1] = Layer == 0 ? moved(e[3], p.zero) : e[3];
    const std::uint32_t to = buffer<Layer>(t) + me.line;
    const bool some = Layer == 1 || me.piece() < 3;  // the first layer has three pieces of eight channels
#pragma unroll
    for (int k = 0; k < 6; ++k)
      if (some) ptx::sts128(to + static_cast<unsigned>(k * kPlane), words(d[k]));
  }
  template <int Layer>
  __device__ __forceinline__ void fetch(int t, Six& m, const Lane& me) const {
    const std::uint32_t from = buffer<Layer>(t) + me.line;
#pragma unroll
    for (int k = 0; k < 6; ++k) m[k] = eight(ptx::lds128(from + static_cast<unsigned>(k * kPlane)));
  }

  __device__ __forceinline__ static void activate(Quad& o, __half2 slope) {
#pragma unroll
    for (int k = 0; k < 4; ++k) o[k] = {rectified(o[k].a, slope), rectified(o[k].b, slope)};
  }
  __device__ __forceinline__ static int edge(int v, int end) { return v == 0 ? 0 : v == end - 1 ? 2 : 1; }
  __device__ __forceinline__ Eight constant(int k, int row, int column, int piece) const {
    return load(p.bias + (bias_at(k, row, column) + piece * 8) * 2);
  }
  template <int Layer>
  __device__ __forceinline__ void hold(Act& act, int strip, const Lane& me) const {
    if (act.strip == strip) return;
    act.strip = strip;
    const int x = left(strip) + 1 + Layer + me.column();
    if (within(x, p.width)) {
      act.bias = Layer == 0 ? constant(support(strip), 1, edge(x, p.width), me.piece())
                            : constant(kSupports, 0, 0, me.piece());
      act.slope = __float2half2_rn(p.slope);
    } else {
      const __half2 low = __float2half2_rn(-30000.F);
      act.bias = {{low, low}, {low, low}};
      act.slope = __float2half2_rn(0.F);
    }
  }
  // Zeros in the rows outside the image, from the row y.
  __device__ __forceinline__ void trim(Quad& o, int y) const {
    if (y >= 0 && y + 4 <= p.height) return;
    const __half2 none = __float2half2_rn(0.F);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (!within(y + k, p.height)) o[k] = {{none, none}, {none, none}};
  }
  // The first and the last row of the image lack a row of the time: the difference, before the slope.
  __device__ __forceinline__ void edges(Quad& o, const Spot& at, const Lane& me) const {
#pragma unroll 1
    for (int side = 0; side < 3; side += 2) {
      const int row = (side == 0 ? 0 : p.height - 1) - 4 * at.step, x = left(at.strip) + 1 + me.column();
      if (!within(row, 4)) continue;
      const int k = support(at.strip), column = edge(x, p.width);
      const Eight more = constant(k, side, column, me.piece()) - constant(k, 1, column, me.piece());
#pragma unroll
      for (int i = 0; i < 4; ++i)
        if (i == row) o[i] = o[i] + more;
    }
  }

  // The outputs of the second layer, whose sums came in the step before, to the third one.
  template <bool Calm>
  __device__ __forceinline__ void second(int t, State& z, const Lane& me) const {
    Spot at{0, 0};
    if constexpr (!Calm) {
      at = spot(max(t - kStage, 0));
      hold<1>(z.act[1], at.strip, me);
    }
    Quad o;
    residual::to_pixels(z.sums, z.act[1].bias, o);
    activate(o, z.act[1].slope);
    if constexpr (!Calm) trim(o, 4 * at.step - 1);
    const std::uint32_t to = pixels(t) + me.pixels;
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (me.used()) ptx::sts128(to + static_cast<unsigned>(k * kPlane), words(o[k]));
  }
  // An output of the head, over the pixels left kAhead steps before.
  template <bool Calm>
  __device__ __forceinline__ void output(int t, const State& z, Course& c, const Lane& me) const {
    const std::uint32_t from = pixels(t) + me.sums;
    __half2 v[3];
#pragma unroll
    for (int tap = 0; tap < 3; ++tap) {
      std::uint32_t w;
      asm volatile("ld.shared.u16 %0, [%1];" : "=r"(w) : "r"(from + static_cast<unsigned>(tap * kPlane)));
      v[tap] = as_half2(w);
    }
    const __half sum = __low2half(__hadd2(__hadd2(v[0], v[1]), v[2]));
    if constexpr (!Calm) {
      const int i = max(t - kDepth, 0);
      const Spot at = spot(i);
      place_out(i, c, me);
      c.live = c.live && t >= kDepth && within(4 * at.step - 2 + me.mover, p.height) &&
               at.step >= (i < first ? step0 : 0);
    }
    if (c.live)
      *reinterpret_cast<__half*>(c.out) =
          __hadd(__hadd(sum, __high2half(as_half2(z.mask))), __float2half_rn(p.last_bias));
    if constexpr (Calm) c.out += 4 * p.row2;
  }
  // The outputs of the first layer, from its sums m, to the points of the second one. Returns a zero that is
  // not known before they are made.
  template <bool Calm>
  __device__ __forceinline__ unsigned between(int t, const Six& m, State& z, const Lane& me) const {
    Spot at{0, 0};
    if constexpr (!Calm) {
      at = spot(min(t, steps - 1));
      hold<0>(z.act[0], at.strip, me);
    }
    Quad o;
    residual::to_pixels(m, z.act[0].bias, o);
    if constexpr (!Calm) edges(o, at, me);
    activate(o, z.act[0].slope);
    if constexpr (!Calm) trim(o, 4 * at.step);
    put<1>(t, z.between, o, me);
    const uint4 w = words(o[3]);
    return (w.x ^ w.y ^ w.z ^ w.w) & p.zero;
  }

  // Calm: every row is in the image, and all the layers are in the same strip.
  template <bool Calm>
  __device__ __forceinline__ void beat(int t, State& z, Course& c, const Lane& me) const {
    multiplied<0>(t).wait(all_sums<0>(t), z.seen);
    second<Calm>(t, z, me);
    Six m;
    fetch<0>(t, m, me);
    output<Calm>(t, z, c, me);
    const int seen = Calm ? multiplied<1>(t - kLag).look() : 0;
    const unsigned late = between<Calm>(t, m, z, me);
    add_flow(z, me);
    // The rows asked are still on their way: nothing should wait for them before the outputs above are made.
    z.next[1] = moved(z.next[1], late);
    z.next[2] = moved(z.next[2], late);
    put<0>(t + kAhead, z.above, z.next, me);
    asm volatile("fence.acq_rel.cta;" ::: "memory");
    turned<1>(t).add();
    turned<0>(t + kAhead).add();
    ask<Calm>(t + kAhead + 1, z, c, me);
    if (Calm || within(t - kLag, steps)) {
      multiplied<1>(t - kLag).wait(all_sums<1>(t - kLag), seen);
      fetch<1>(t - kLag, z.sums, me);
    }
    z.seen = multiplied<0>(t + 1).look();
  }
  // How many steps in a row from t change nothing.
  __device__ __forceinline__ int quiet(int t) const {
    if (t >= steps) return 0;
    const int step = spot(t).step;
    if (step - kDepth < (t < first ? max(step0, 1) : 1)) return 0;
    return min(p.full - step, steps - 1 - t) - kAhead;
  }

  __device__ __forceinline__ void move() const {
    const Lane me(warp, lane);
    State z = {};
    z.act[0].strip = z.act[1].strip = -1;
    Course c;
    ask<false>(0, z, c, me);
#pragma unroll 1
    for (int t = 0; t < kAhead; ++t) {
      add_flow(z, me);
      put<0>(t, z.above, z.next, me);
      turned<0>(t).done();
      ask<false>(t + 1, z, c, me);
    }
#pragma unroll 1
    for (int t = 0; t - kDepth < steps;) {
      int calm = quiet(t);
      if (calm <= 0) {
        beat<false>(t, z, c, me);
        ++t;
        continue;
      }
      const int strip = spot(t).strip;
      hold<0>(z.act[0], strip, me);
      hold<1>(z.act[1], strip, me);
      place_in(t + kAhead + 1, c, me);
      place_out(t - kDepth, c, me);
      place_mask(t - kDepth + 1, c, me);
#pragma unroll 1
      do {
        beat<true>(t, z, c, me);
        ++t;
      } while (--calm > 0);
    }
  }
};

__global__ void __launch_bounds__(kThreads, 1) head(const Params p) {
  extern __shared__ __align__(128) unsigned char raw[];
  const int rank = static_cast<int>(blockIdx.x);
  const Worker worker(p, raw, static_cast<int>(threadIdx.x), rank * p.each + min(rank, p.more),
                      p.each + (rank < p.more ? 1 : 0));
  if (threadIdx.x < 4) ptx::sts128(worker.base + kCounts + threadIdx.x * 16, make_uint4(0U, 0U, 0U, 0U));
  __syncthreads();
  if (worker.warp < kPoints)
    worker.multiply<0>();
  else if (worker.warp < kMultipliers)
    worker.multiply<1>();
  else
    worker.move();
}

// --- Weights ---

// The third layer: weight(tap, input) as halves. The column 2 d + e of a tile is the column d of the taps, of
// their rows 0 and 1 in the first tile, of their row 2 then of nothing in the second one.
template <class Weight>
std::vector<std::uint32_t> pack_last(const Weight& weight) {
  std::vector<std::uint32_t> to;
  for (int tile = 0; tile < 2; ++tile)
    for (int sixteen = 0; sixteen < 2; ++sixteen)
      for (int lane = 0; lane < 32; ++lane)
        for (int word = 0; word < 2; ++word) {
          const int column = lane / 8, row = 2 * tile + lane / 4 % 2;
          const int input = 16 * sixteen + 8 * word + 2 * (lane % 4);
          const auto at = [&](int c) { return static_cast<std::uint32_t>(weight(3 * row + column, c)); };
          to.push_back(column < 3 && row < 3 ? at(input) | at(input + 1) << 16U : 0U);
        }
  return to;
}

}  // namespace kirari::gpu::cuda::tfix::head
