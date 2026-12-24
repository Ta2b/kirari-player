// Sections: Geometry; Parameters; The ring; What the block before gives; Sampler; Multipliers; Entry;
// Weights.
//
// The kernel of TemporalFix's assembly (nets/tfix/assembly.h): the input of a block and its first
// convolution, a 3 × 3 of stride 2, in one launch. The input is made of the middle frame and of a support;
// from the second block on, this support is moved by the flow so far, which comes too, with the mask and the
// features of the block before. Of all this, only the flow goes through the card's memory: the block after
// adds its own to it.
//
// The warps of a block work in groups of four, one per quarter of the SM, on strips of the image side by
// side. Two samplers go down a strip, four rows at a time, each with half of the channels: one has the
// support, that the texture units sample, the other the rest. The rows go to a ring of shared memory. Two
// multipliers take them from there, each for a part of the outputs, whose weights it keeps in registers. One
// row of the input in two serves two rows of outputs, and is read once for both.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <type_traits>
#include <vector>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/kernels/conv/residual_parts.cuh"
#include "gpu/nvidia/kernels/count.cuh"
#include "gpu/nvidia/kernels/discard.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/kernels/texel.cuh"
#include "gpu/nvidia/nets/tfix/flow.cuh"
#include "gpu/nvidia/nets/tfix/window.h"

namespace kirari::gpu::cuda::tfix::assembly {

using resident::as_half2;
using resident::as_word;
using resident::within;
using Frag = conv_native::Frag<conv_native::Acc::kF16>;

// --- Geometry ---

inline constexpr int kAcross = 15;  // finished outputs across a strip, of the sixteen of an mma
inline constexpr int kGroups = 4, kSamplers = 2, kMultipliers = 2;  // of a block; per group
inline constexpr int kThreads = kGroups * (kSamplers + kMultipliers) * 32;

// Level: the block, and the size of its input (kernels::tfix_level).
template <int Level>
struct Shape {
  static constexpr bool kFirst = Level == 0;        // no block before, no flow
  static constexpr int kSixteens = kFirst ? 1 : 2;  // of inputs
  static constexpr int kOutputs = kFirst ? 48 : Level == 1 ? 32 : 24;
  // The outputs of the multipliers, by eights: the first one has the most.
  static constexpr int kMost = (kOutputs / 8 + 1) / 2, kLeast = kOutputs / 8 - kMost;

  // Shared memory. A row of the input of a strip, 32 points: those of a same parity together, by eighths of
  // channels. Half a line of 128 bytes between the two parities: the lanes of a sampler, a point each, then
  // never meet on a bank. The last half of the last eighth is zero, for ever.
  static constexpr int kEights = 2 * kSixteens, kPiece = 16 * 16, kParity = kEights * kPiece + 64;
  static constexpr int kRow = 2 * kParity, kBatch = 2 * kRow, kRing = 3;  // two rows; batches of a group
  static constexpr int kCounts = kGroups * kRing * kBatch, kShared = kCounts + kGroups * kRing * 8;
  static_assert(kShared <= 64 * 1024);  // of an RTX 20
};
// What a multiplier of `tiles` eights of outputs keeps in registers: the weights, then the biases.
template <int Level>
__host__ __device__ constexpr int taps(int tiles) {
  return 18 * Shape<Level>::kSixteens * tiles;
}
template <int Level>
__host__ __device__ constexpr int loads(int tiles) {
  return (taps<Level>(tiles) + tiles + 3) / 4;
}
// The output that the column g of the tile n makes, among those of its multiplier: two tiles side by side
// share their sixteen outputs by twos, for a lane to write what it has of both at once.
__host__ __device__ constexpr int output_of(int tiles, int n, int g) {
  return n + 1 < tiles || n % 2 != 0 ? n / 2 * 16 + g / 2 * 4 + n % 2 * 2 + g % 2 : n * 8 + g;
}

// --- Parameters ---

struct Params {
  const Table* table = nullptr;
  int first = 0, supports = 1;  // of the launch
  // From the second block on. The middle frame at this level, sixteen bytes per point (window.h), and the
  // bytes from a row to the next.
  const char* centre = nullptr;
  int centre_row = 0;
  // What the block before returned, and how many rows and columns of its input there are for one of this one.
  BlockFlow before;
  float down = 1.F, across = 1.F;
  char* flow = nullptr;  // that of this input: two halves per point

  char* out = nullptr;        // halves by pixel, all the outputs
  int height = 0, width = 0;  // of the input
  int oh = 0, ow = 0;         // of the output
  int wides = 0;              // of a support: strips by fours
  const uint4* w = nullptr;   // pack
  float slope = 1.F;          // of the activation, for negative sums; at most 1
  unsigned zero = 0;          // always: the compiler does not know it
  Dead dead;                  // what the launches before have finished with
};
inline void cut(Params& p, int height, int width) {
  p.height = height;
  p.width = width;
  p.oh = (height + 1) / 2;
  p.ow = (width + 1) / 2;
  p.wides = (p.ow + kGroups * kAcross - 1) / (kGroups * kAcross);
}

// --- The ring ---

// The part of the work of a group: the rows [first, end) of the output of a strip.
struct Segment {
  int support, strip, first, end;
};

// The batches of a group in shared memory: the rows 2b - 1 and 2b of the input. For each place, how many
// threads have left something there, and how many are done with it.
template <int Level>
struct Ring {
  using S = Shape<Level>;
  std::uint32_t base, counts;
  __device__ __forceinline__ static unsigned slot(int t) { return static_cast<unsigned>(t) % S::kRing; }
  __device__ __forceinline__ static int uses(int t) {
    return static_cast<int>(static_cast<unsigned>(t) / static_cast<unsigned>(S::kRing));
  }
  __device__ __forceinline__ std::uint32_t batch(int t) const { return base + slot(t) * S::kBatch; }
  __device__ __forceinline__ Count left(int t) const { return Count(counts + slot(t) * 8); }
  __device__ __forceinline__ Count taken(int t) const { return Count(counts + slot(t) * 8 + 4); }
};

// --- What the block before gives ---

// At a point of its output, or between: the flow; or the rest, the eight features by twos, then the mask.
struct Flow {
  using Asked = std::uint32_t;
  float x, y;
  __device__ __forceinline__ static Asked ask(const char* point) {
    return __ldg(reinterpret_cast<const std::uint32_t*>(point));
  }
  __device__ __forceinline__ static Flow read(const Asked& a) {
    const float2 v = ptx::unpack_half2(a);
    return {v.x, v.y};
  }
  // k · a + b
  __device__ __forceinline__ static Flow fma(float k, const Flow& a, const Flow& b) {
    return {fmaf(k, a.x, b.x), fmaf(k, a.y, b.y)};
  }
  __device__ __forceinline__ static Flow mix(float t, const Flow& a, const Flow& b) {
    return {fmaf(t, b.x - a.x, a.x), fmaf(t, b.y - a.y, a.y)};
  }
};
struct Rest {
  struct Asked {
    uint4 features;
    std::uint32_t mask;
  };
  __half2 v[5];
  __device__ __forceinline__ static Asked ask(const char* point) {
    return {__ldg(reinterpret_cast<const uint4*>(point + 16)),
            __ldg(reinterpret_cast<const std::uint32_t*>(point + 4))};
  }
  __device__ __forceinline__ static Rest read(const Asked& a) {
    return {as_half2(a.features.x), as_half2(a.features.y), as_half2(a.features.z), as_half2(a.features.w),
            as_half2(a.mask)};
  }
  __device__ __forceinline__ static Rest fma(float k, const Rest& a, const Rest& b) {
    const __half2 by = __float2half2_rn(k);
    Rest r;
#pragma unroll
    for (int i = 0; i < 5; ++i) r.v[i] = __hfma2(by, a.v[i], b.v[i]);
    return r;
  }
  __device__ __forceinline__ static Rest mix(float t, const Rest& a, const Rest& b) {
    const __half2 far = __float2half2_rn(t);
    Rest r;
#pragma unroll
    for (int i = 0; i < 5; ++i) r.v[i] = __hfma2(far, __hsub2(b.v[i], a.v[i]), a.v[i]);
    return r;
  }
};

// This at the points of a column, row after row, by turns of kRows. The column is between two of the input of
// the block before, where what it returned is enlarged four times: so between three columns of the latter at
// most. Given: the flow that this block was given comes on top. What a turn needs is asked in the one before:
// a row of the table at most, three of the flow.
inline constexpr int kRows = 4;
template <class V, bool Given>
class Enlarged {
 public:
  // y: the first row of the first turn.
  __device__ __forceinline__ Enlarged(const Params& params, int support, int x, int y) : p(params) {
    const BlockFlow& f = p.before;
    const Between at = between(x, p.width, p.across, f.width);
    const int next = min(at.before + 1, f.width - 1);
    const Between left = between(at.before, f.width, f.across, f.table_width),
                  right = between(next, f.width, f.across, f.table_width);
    const auto from = static_cast<unsigned>(support * f.next_table());
#pragma unroll
    for (int i = 0; i < 3; ++i)
      columns_[i] = from + static_cast<unsigned>(min(left.before + i, f.table_width - 1) * BlockFlow::kPoint);
    const bool same = right.before == left.before;
    const float near = 1.F - at.t;
    weights_[0] = near * (1.F - left.t) + (same ? at.t * (1.F - right.t) : 0.F);
    weights_[1] = near * left.t + (same ? at.t * right.t : at.t * (1.F - right.t));
    weights_[2] = same ? 0.F : at.t * right.t;
    if constexpr (Given) {
      const auto given = static_cast<unsigned>(support * f.next_given());
      given_[0] = given + static_cast<unsigned>(at.before * BlockFlow::kGiven);
      given_[1] = given + static_cast<unsigned>(next * BlockFlow::kGiven);
      far_ = at.t;
    }
    row_ = between(y, p.height, p.down, f.height).before;
    line_ = between(row_, f.height, f.down, f.table_height).before;
    const Three first[3] = {line(line_), line(line_ + 1), line(line_ + 2)};
    ask_given(row_);
#pragma unroll
    for (int i = 0; i < 3; ++i) lines_[i] = across(first[i]);
    rows_[0] = made(row_);
    rows_[1] = made(row_ + 1);
    ask();
  }

  // Before the rows of a turn, and after them.
  __device__ __forceinline__ void arrive() { lines_[2] = across(coming_); }
  __device__ __forceinline__ void ask() {
    coming_ = line(line_ + 2);
    ask_given(row_ + 2);
  }
  // At the row y: that of the last call, or the next one.
  __device__ __forceinline__ V at(int y) {
    const Between down = between(y, p.height, p.down, p.before.height);
    if (down.before > row_) {
      ++row_;
      rows_[0] = rows_[1];
      rows_[1] = made(row_ + 1);
    }
    return V::mix(down.t, rows_[0], rows_[1]);
  }

 private:
  struct Three {
    typename V::Asked of[3];
  };
  __device__ __forceinline__ Three line(int at) const {
    const char* const from = p.before.table + static_cast<unsigned>(min(at, p.before.table_height - 1) *
                                                                    p.before.table_width * BlockFlow::kPoint);
    return {V::ask(from + columns_[0]), V::ask(from + columns_[1]), V::ask(from + columns_[2])};
  }
  __device__ __forceinline__ V across(const Three& a) const {
    return V::fma(weights_[2], V::read(a.of[2]),
                  V::fma(weights_[1], V::read(a.of[1]), V::fma(weights_[0], V::read(a.of[0]), V{})));
  }
  __device__ __forceinline__ void ask_given(int row) {
    if constexpr (Given)
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        const char* const from = p.before.given + static_cast<unsigned>(min(row + i, p.before.height - 1) *
                                                                        p.before.width * BlockFlow::kGiven);
        flows_[i][0] = __ldg(reinterpret_cast<const std::uint32_t*>(from + given_[0]));
        flows_[i][1] = __ldg(reinterpret_cast<const std::uint32_t*>(from + given_[1]));
      }
  }
  // At the next row of the input of the block before.
  __device__ __forceinline__ V made(int row) {
    const Between down = between(row, p.before.height, p.before.down, p.before.table_height);
    if (down.before > line_) {
      ++line_;
      lines_[0] = lines_[1];
      lines_[1] = lines_[2];
    }
    V v = V::mix(down.t, lines_[0], lines_[1]);
    if constexpr (Given) {
      const V given = V::mix(far_, V::read(flows_[0][0]), V::read(flows_[0][1]));
      v.x += given.x;
      v.y += given.y;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        flows_[i][0] = flows_[i + 1][0];
        flows_[i][1] = flows_[i + 1][1];
      }
    }
    return v;
  }

  const Params& p;
  unsigned columns_[3], given_[2];
  float weights_[3], far_;
  int row_, line_;        // the first of `rows_`, that of `lines_`
  V rows_[2], lines_[3];  // the last line is the next one
  Three coming_;
  std::uint32_t flows_[3][2];
};

// --- Samplers ---

// The times of the supports.
static __constant__ float kTimes[kernels::kTfixSupports] = {kernels::kTfixTime[0], kernels::kTfixTime[1],
                                                            kernels::kTfixTime[2], kernels::kTfixTime[3],
                                                            kernels::kTfixTime[4], kernels::kTfixTime[5]};

// What the samplers share. A lane has a column of the input, and goes down it by turns of two batches, that
// is four rows.
template <int Level>
struct Sampler {
  using S = Shape<Level>;
  static constexpr int kTurn = kRows / 2;
  const Params& p;
  const Ring<Level> ring;
  const int lane;

  __device__ __forceinline__ int column(const Segment& s) const { return 2 * kAcross * s.strip - 1 + lane; }
  // The closest one of the input; the row r of the turn that starts with the batch b, the same.
  __device__ __forceinline__ int inside(int x) const { return min(max(x, 0), p.width - 1); }
  __device__ __forceinline__ int row(int b, int r) const { return min(max(2 * b - 1 + r, 0), p.height - 1); }

  // What a lane has of the batch b goes to the place t of the ring; zeros outside the input.
  template <class Point>
  __device__ __forceinline__ void put(int t, int b, int x, const Point (&points)[2]) const {
    ring.taken(t).wait(Ring<Level>::uses(t) * (kMultipliers * 32));
    const std::uint32_t to =
        ring.batch(t) + static_cast<std::uint32_t>((lane & 1) * S::kParity + (lane >> 1) * 16);
#pragma unroll
    for (int i = 0; i < 2; ++i) points[i].store(to + static_cast<std::uint32_t>(i * S::kRow));
    if (x - lane < 0 || x - lane + 31 >= p.width || b == 0 || 2 * b >= p.height) {
#pragma unroll
      for (int i = 0; i < 2; ++i)
        if (!within(x, p.width) || !within(2 * b - 1 + i, p.height))
          Point{}.store(to + static_cast<std::uint32_t>(i * S::kRow));
      __syncwarp();
    }
    ring.left(t).done();
  }
  // A loop that never runs: what is written before it stays before.
  __device__ __forceinline__ void apart(int at) const {
#pragma unroll 1
    for (std::uint32_t n = static_cast<std::uint32_t>(at) & p.zero; n != 0U; --n)
      asm volatile("membar.cta;" ::: "memory");
  }
  __device__ __forceinline__ static void word(std::uint32_t at, std::uint32_t v) {
    asm volatile("st.shared.b32 [%0], %1;" ::"r"(at), "r"(v) : "memory");
  }
};

// The support and its time, moved by the flow from the second block on; then the flow.
template <int Level>
struct Moved {
  using S = Shape<Level>;
  using FlowsBefore = Enlarged<Flow, (Level > 1)>;
  const Sampler<Level> of;

  struct Point {
    uint4 support;
    std::uint32_t flow;
    __device__ __forceinline__ void store(std::uint32_t at) const {
      ptx::sts128(at, support);
      if constexpr (!S::kFirst) Sampler<Level>::word(at + 3 * S::kPiece + 4, flow);
    }
  };
  // What the lane reads and writes in a strip, always in the same column.
  struct Course {
    int x;
    float at;                      // in the textures
    bool mine;                     // whether to write the flow of the column
    std::uint32_t time;            // of the support, in the high half
    cudaTextureObject_t image[3];  // of the support: its colours, its traits by twos
    const char* coarse;            // the support, for the first block
    char* flow;
  };
  __device__ __forceinline__ Course course(const Segment& s) const {
    const Params& p = of.p;
    const Frame* const frame = p.table->frames + frame_of(s.support);
    const int x = of.column(s), inside = of.inside(x);
    Course c{};
    c.x = x;
    c.at = static_cast<float>(x) + .5F;
    c.time = static_cast<std::uint32_t>(__half_as_ushort(__float2half_rn(kTimes[s.support]))) << 16U;
    if constexpr (S::kFirst) {
      c.coarse = static_cast<const char*>(frame->coarse) + inside * 16;
    } else {
      const auto* const level = frame->levels + (Level - 1);
      c.image[0] = __ldg(&level->colours);
      c.image[1] = __ldg(&level->traits[0]);
      c.image[2] = __ldg(&level->traits[1]);
      c.flow = p.flow + (static_cast<long>(s.support) * p.height * p.width + inside) * 4;
      c.mine = within(x, p.width) && of.lane > 0 && of.lane <= 2 * kAcross;
    }
    return c;
  }

  // The rows of a turn, on their way.
  struct Sampled {
    Texel of[3];
  };
  using Support = std::conditional_t<S::kFirst, uint4, Sampled>;
  struct Flight {
    Support support[kRows];
    std::uint32_t flow[kRows];
  };
  __device__ __forceinline__ static uint4 words(const uint4& v, std::uint32_t time) {
    return make_uint4(v.x, v.y | time, v.z, v.w);
  }
  __device__ __forceinline__ static uint4 words(const Sampled& v, std::uint32_t time) {
    return make_uint4(v.of[0].pair(0), (v.of[0].pair(1) & 0xffffU) | time, v.of[1].pair(0), v.of[2].pair(0));
  }
  __device__ __forceinline__ void put(int t, int b, int r, const Course& c, const Flight& f) const {
    const Point points[2] = {{words(f.support[r], c.time), f.flow[r]},
                             {words(f.support[r + 1], c.time), f.flow[r + 1]}};
    of.put(t, b, c.x, points);
  }

  // Where they are in the support, and their flows, twice that of the block before.
  struct Aim {
    float x[kRows], y[kRows];
    std::uint32_t flow[kRows];
  };
  // The first batch of the turn: b, of the segment s.
  __device__ __forceinline__ void aim(Aim& a, FlowsBefore& flows, const Course& c, const Segment& s,
                                      int b) const {
    flows.arrive();
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const int y = 2 * b - 1 + r;
      const Flow v = flows.at(y);
      const float fx = 2.F * v.x, fy = 2.F * v.y;
      a.x[r] = c.at + fx;
      a.y[r] = static_cast<float>(y) + .5F + fy;
      a.flow[r] = as_word(__floats2half2_rn(fx, fy));
      if (c.mine && y >= 2 * s.first && y < min(2 * s.end, of.p.height))
        *reinterpret_cast<std::uint32_t*>(c.flow + static_cast<unsigned>(y * of.p.width * 4)) = a.flow[r];
    }
  }
  __device__ __forceinline__ void leave(const Aim& a, const Course& c, int b, Flight& f) const {
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      if constexpr (S::kFirst) {
        const auto before = static_cast<unsigned>(of.row(b, r) * of.p.width * 16);
        f.support[r] = __ldg(reinterpret_cast<const uint4*>(c.coarse + before));
      } else {
#pragma unroll
        for (int k = 0; k < 3; ++k) f.support[r].of[k] = texel(c.image[k], a.x[r], a.y[r]);
      }
      f.flow[r] = a.flow[r];
    }
  }

  // The batches first to end of a segment; t: how many the ring has seen. The compiler copies what goes from
  // a turn to the next, and waits for it to do so: what a turn asks, it uses, and the positions of the next
  // one are made while the texture units work.
  __device__ __forceinline__ void descend(const Segment& s, int& t) const {
    constexpr int kTurn = Sampler<Level>::kTurn;
    const Course c = course(s);
    Flight flight;
    Aim next{};
    if constexpr (S::kFirst) {
#pragma unroll 1
      for (int b = s.first;; b += kTurn) {
        leave(next, c, b, flight);
        put(t++, b, 0, c, flight);
        if (b == s.end) return;
        put(t++, b + 1, 2, c, flight);
        if (b + 1 == s.end) return;
      }
    } else {
      FlowsBefore flows(of.p, s.support, c.x, 2 * s.first - 1);
      aim(next, flows, c, s, s.first);
#pragma unroll 1
      for (int b = s.first;; b += kTurn) {
        leave(next, c, b, flight);
        flows.ask();
        of.apart(b);
        aim(next, flows, c, s, b + kTurn);
        of.apart(b);
        put(t++, b, 0, c, flight);
        if (b == s.end) return;
        put(t++, b + 1, 2, c, flight);
        if (b + 1 == s.end) return;
      }
    }
  }
};

// The middle frame, then, from the second block on, the features and the mask of the block before.
template <int Level>
struct Still {
  using S = Shape<Level>;
  using RestBefore = Enlarged<Rest, false>;
  const Sampler<Level> of;

  struct Point {
    uint4 centre, features;
    std::uint32_t mask;
    __device__ __forceinline__ void store(std::uint32_t at) const {
      ptx::sts128(at + S::kPiece, centre);
      if constexpr (!S::kFirst) {
        ptx::sts128(at + 2 * S::kPiece, features);
        Sampler<Level>::word(at + 3 * S::kPiece, mask);
      }
    }
  };
  struct Flight {
    uint4 centre[kRows];
  };
  // The rows of the turn whose first batch is b.
  __device__ __forceinline__ void leave(const char* column, int row, int b, Flight& f) const {
#pragma unroll
    for (int r = 0; r < kRows; ++r)
      f.centre[r] = __ldg(reinterpret_cast<const uint4*>(column + static_cast<unsigned>(of.row(b, r) * row)));
  }
  __device__ __forceinline__ void put(int t, int b, int r, int x, const Flight& f, RestBefore* rest) const {
    Point points[2] = {};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      points[i].centre = f.centre[r + i];
      if constexpr (!S::kFirst) {
        const Rest v = rest->at(2 * b - 1 + i);
        points[i].features = make_uint4(as_word(v.v[0]), as_word(v.v[1]), as_word(v.v[2]), as_word(v.v[3]));
        points[i].mask = as_word(v.v[4]);
      }
    }
    of.put(t, b, x, points);
  }

  // As the other sampler.
  __device__ __forceinline__ void descend(const Segment& s, int& t) const {
    constexpr int kTurn = Sampler<Level>::kTurn;
    const Params& p = of.p;
    const int x = of.column(s);
    Flight flight;
    if constexpr (S::kFirst) {
      const char* const column =
          static_cast<const char*>(p.table->frames[kernels::kTfixCenter].coarse) + of.inside(x) * 16;
      leave(column, p.width * 16, s.first, flight);
#pragma unroll 1
      for (int b = s.first;; b += kTurn) {
        put(t++, b, 0, x, flight, nullptr);
        if (b == s.end) return;
        put(t++, b + 1, 2, x, flight, nullptr);
        if (b + 1 == s.end) return;
        of.apart(b);
        leave(column, p.width * 16, b + kTurn, flight);
      }
    } else {
      const char* const column = p.centre + of.inside(x) * 16;
      RestBefore rest(p, s.support, x, 2 * s.first - 1);
      leave(column, p.centre_row, s.first, flight);
#pragma unroll 1
      for (int b = s.first;; b += kTurn) {
        rest.arrive();
        put(t++, b, 0, x, flight, &rest);
        if (b == s.end) return;
        put(t++, b + 1, 2, x, flight, &rest);
        if (b + 1 == s.end) return;
        of.apart(b);
        leave(column, p.centre_row, b + kTurn, flight);
        rest.ask();
        of.apart(b);
      }
    }
  }
};

// --- Multipliers ---

// Tiles: its outputs, by eights; the first is the tile `tile` of the layer.
template <int Level, int Tiles>
struct Multiplier {
  using S = Shape<Level>;
  const Params& p;
  const Ring<Level> ring;
  const int lane, tile;

  // By eights of outputs, by sixteens of inputs, then by taps.
  struct Held {
    uint2 taps[Tiles][S::kSixteens][9];
    std::uint32_t bias[Tiles];
  };
  __device__ __forceinline__ void weights(Held& w) const {
    constexpr int kTaps = taps<Level>(Tiles), kTile = 18 * S::kSixteens;
    const uint4* const from = p.w + ((tile == 0 ? 0 : loads<Level>(S::kMost)) * 32 + lane);
#pragma unroll
    for (int n = 0; n < loads<Level>(Tiles); ++n) {
      const uint4 v = __ldg(from + n * 32);
      const std::uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int at = 4 * n + i;
        if (at < kTaps) {
          uint2& tap = w.taps[at / kTile][at / 18 % S::kSixteens][at / 2 % 9];
          (at % 2 == 0 ? tap.x : tap.y) = words[i];
        } else if (at < kTaps + Tiles) {
          w.bias[at - kTaps] = words[i];
        }
      }
    }
  }

  // The sums of a row of outputs: those that the columns 2x - 1 and 2x of the input make of the output x of
  // the strip, and those that the columns 2x + 1 make of it, one place further.
  struct Sums {
    Frag own[Tiles], after[Tiles];
    __device__ __forceinline__ void start(const Held& w) {
#pragma unroll
      for (int n = 0; n < Tiles; ++n) {
        own[n].r[0] = own[n].r[1] = w.bias[n];
        after[n].clear();
      }
    }
  };
  // The products of a row of the input, at `at` in the ring, for the row of outputs `up` where it is the row
  // Up of the taps, and for `down` where it is their row Down. -1: none.
  template <int Up, int Down>
  __device__ __forceinline__ void row(const Held& w, std::uint32_t at, Sums& up, Sums& down) const {
    const std::uint32_t from = at + static_cast<std::uint32_t>((lane & 15) * 16 + (lane >> 4) * S::kPiece);
#pragma unroll
    for (int k = 0; k < S::kSixteens; ++k) {
      std::uint32_t beside[4], on[4];
      ptx::ldmatrix4(beside, from + static_cast<std::uint32_t>(2 * k * S::kPiece));
      ptx::ldmatrix4(on, from + static_cast<std::uint32_t>(2 * k * S::kPiece + S::kParity));
      const auto add = [&](Frag(&sums)[Tiles], const std::uint32_t (&in)[4], int tap) {
#pragma unroll
        for (int n = 0; n < Tiles; ++n) sums[n].mma(in, w.taps[n][k][tap].x, w.taps[n][k][tap].y);
      };
#pragma unroll
      for (int dx = 0; dx < 3; ++dx) {
        const std::uint32_t (&in)[4] = dx == 1 ? on : beside;
        if constexpr (Up >= 0) add(dx == 2 ? up.after : up.own, in, 3 * Up + dx);
        if constexpr (Down >= 0) add(dx == 2 ? down.after : down.own, in, 3 * Down + dx);
      }
    }
  }

  __device__ __forceinline__ void store(const Sums& s, const Segment& of, int y) const {
    const __half2 slope = __float2half2_rn(p.slope);
    const int next = (lane + 4) & 31;
    std::uint32_t v[2][Tiles];
#pragma unroll
    for (int n = 0; n < Tiles; ++n) {
      const std::uint32_t low = __shfl_sync(0xffffffffU, s.after[n].r[0], next),
                          high = __shfl_sync(0xffffffffU, s.after[n].r[1], next);
      v[0][n] = as_word(
          resident::rectified(__hadd2(as_half2(s.own[n].r[0]), as_half2(lane < 28 ? low : high)), slope));
      v[1][n] = as_word(resident::rectified(__hadd2(as_half2(s.own[n].r[1]), as_half2(high)), slope));
    }
    const int x = of.strip * kAcross + (lane >> 2);
    char* const to =
        p.out + ((static_cast<long>(of.support) * p.oh + y) * p.ow + x) * (S::kOutputs * 2) + tile * 16;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      // The sixteenth output, in the last lanes of the second half, is not finished.
      if (x + 8 * h >= p.ow || (h == 1 && lane >= 28)) continue;
      char* const at = to + h * 8 * (S::kOutputs * 2);
#pragma unroll
      for (int n = 0; n < Tiles; n += 2) {
        if (n + 1 < Tiles)
          *reinterpret_cast<uint2*>(at + n * 16 + (lane & 3) * 8) = {v[h][n],
                                                                     v[h][n + 1 < Tiles ? n + 1 : 0]};
        else
          *reinterpret_cast<std::uint32_t*>(at + n * 16 + (lane & 3) * 4) = v[h][n];
      }
    }
  }

  __device__ __forceinline__ void descend(const Segment& s, int& t, const Held& w) const {
    Sums up, down;
    up.start(w);
#pragma unroll 1
    for (int b = s.first;; ++b, ++t) {
      ring.left(t).wait((Ring<Level>::uses(t) + 1) * (kSamplers * 32));
      const std::uint32_t at = ring.batch(t);
      down.start(w);
      if (b == s.first)
        row<-1, 0>(w, at, up, down);
      else if (b == s.end)
        row<2, -1>(w, at, up, down);
      else
        row<2, 0>(w, at, up, down);
      if (b != s.end) row<-1, 1>(w, at + S::kRow, up, down);
      ring.taken(t).done();
      if (b != s.first) store(up, s, b - 1);
      if (b == s.end) break;
      up = down;
    }
    ++t;
  }
};

// --- Entry ---

// The zeros that no sampler writes, by the four warps of a group: sixteen points of a row and of a parity for
// half a warp.
template <int Level>
__device__ __forceinline__ void nothing(const Ring<Level>& ring, int lane, int quarter) {
  using S = Shape<Level>;
  constexpr int kRowsOfAll = 4 * S::kRing;  // by parity
#pragma unroll
  for (int i = 2 * quarter + (lane >> 4); i < kRowsOfAll; i += 8)
    resident::sts64(ring.base + static_cast<std::uint32_t>(i / 2 * S::kRow + i % 2 * S::kParity +
                                                           3 * S::kPiece + (lane & 15) * 16 + 8),
                    0U, 0U);
}

// Throws: with what p.dead holds to throw away.
template <int Level, bool Throws>
__global__ void __launch_bounds__(kThreads, 1) assemble(const Params p) {
  if constexpr (Throws) discard(p.dead);
  using S = Shape<Level>;
  extern __shared__ __align__(128) unsigned char raw[];
  const std::uint32_t base = ptx::smem_u32(raw);
  const int thread = static_cast<int>(threadIdx.x), warp = thread >> 5, lane = thread & 31;
  const int group = warp % kGroups, rank = warp / kGroups - kSamplers;  // of the multipliers: 0 or 1
  const Ring<Level> ring{base + static_cast<std::uint32_t>(group * S::kRing * S::kBatch),
                         base + S::kCounts + static_cast<std::uint32_t>(group * S::kRing * 8)};
  if (thread < kGroups * S::kRing)
    resident::sts64(base + S::kCounts + static_cast<std::uint32_t>(thread * 8), 0U, 0U);
  if constexpr (!S::kFirst) nothing(ring, lane, warp / kGroups);
  __syncthreads();

  // The rows of the strips by fours, one four after the other, then one support after the other, shared
  // between the blocks of the launch. A strip per group.
  const unsigned rows = static_cast<unsigned>(p.oh), wides = static_cast<unsigned>(p.wides),
                 all = static_cast<unsigned>(p.supports) * wides * rows;
  const unsigned from = blockIdx.x * all / gridDim.x, to = (blockIdx.x + 1) * all / gridDim.x;
  const auto segments = [&](const auto& each) {
    int t = 0;
#pragma unroll 1
    for (unsigned u = from; u < to;) {
      const unsigned wide = u / rows, first = u - wide * rows, count = umin(rows - first, to - u);
      const unsigned support = wide / wides;
      const int strip = static_cast<int>((wide - support * wides) * kGroups) + group;
      if (strip * kAcross < p.ow)
        each(Segment{p.first + static_cast<int>(support), strip, static_cast<int>(first),
                     static_cast<int>(first + count)},
             t);
      u += count;
    }
  };
  const auto multiply = [&](const auto& multiplier) {
    typename std::remove_reference_t<decltype(multiplier)>::Held w;
    multiplier.weights(w);
    segments([&](const Segment& s, int& t) { multiplier.descend(s, t, w); });
  };
  const Sampler<Level> sampler{p, ring, lane};
  if (rank == -kSamplers) {
    segments([&](const Segment& s, int& t) { Moved<Level>{sampler}.descend(s, t); });
  } else if (rank < 0) {
    segments([&](const Segment& s, int& t) { Still<Level>{sampler}.descend(s, t); });
  } else if (S::kMost == S::kLeast || rank == 0) {
    multiply(Multiplier<Level, S::kMost>{p, ring, lane, rank * S::kMost});
  } else {
    multiply(Multiplier<Level, S::kLeast>{p, ring, lane, S::kMost});
  }
}

// --- Weights ---

// The channel of the input in the graph (kernels/ref/tfix_fused.h) that each one of a point holds; -1:
// nothing. The first block stops at sixteen.
inline constexpr std::array<int, 32> kInputOf{3,  4,  5,  14, 10, 11, 12, 13,   // the support, the time
                                              0,  1,  2,  -1, 6,  7,  8,  9,    // the middle frame
                                              16, 17, 18, 19, 20, 21, 22, 23,   // the features
                                              15, -1, 24, 25, -1, -1, -1, -1};  // the mask, the flow

// The weights in the order of the registers of the multipliers, one after the other. weight(output, tap,
// input), bias(output).
template <int Level, class Weight, class Bias>
std::vector<std::uint32_t> pack(const Weight& weight, const Bias& bias) {
  using S = Shape<Level>;
  const auto half = [](float v) -> std::uint32_t { return __half_as_ushort(__float2half_rn(v)); };
  std::vector<std::uint32_t> to;
  for (const int tiles : {S::kMost, S::kLeast}) {
    const int before = tiles == S::kMost && to.empty() ? 0 : S::kMost * 8;
    const auto output = [&](int n, int g) { return before + output_of(tiles, n, g); };
    for (int n = 0; n < loads<Level>(tiles); ++n)
      for (int lane = 0; lane < 32; ++lane)
        for (int i = 0; i < 4; ++i) {
          const int at = 4 * n + i, c = lane % 4;
          std::uint32_t word = 0;
          if (at < taps<Level>(tiles)) {
            const int o = output(at / (18 * S::kSixteens), lane / 4), tap = at / 2 % 9,
                      in = at / 18 % S::kSixteens * 16 + at % 2 * 8 + 2 * c;
            const auto of = [&](int k) {
              const int from = kInputOf[static_cast<std::size_t>(k)];
              return from < 0 ? 0U : half(weight(o, tap, from));
            };
            word = of(in) | of(in + 1) << 16U;
          } else if (at < taps<Level>(tiles) + tiles) {
            const int tile = at - taps<Level>(tiles);
            word = half(bias(output(tile, 2 * c))) | half(bias(output(tile, 2 * c + 1))) << 16U;
          }
          to.push_back(word);
        }
  }
  return to;
}

}  // namespace kirari::gpu::cuda::tfix::assembly
