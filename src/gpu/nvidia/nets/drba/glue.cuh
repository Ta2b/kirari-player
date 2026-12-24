// Sections: Geometry; Parameters; What a point is made of; Feeders; Multipliers; Entry; Weights.
//
// The kernel of DistilDRBA's assembly (nets/drba/glue.h): the input of a block and its first convolution, a
// 3 × 3 of stride 2, in one launch. The input itself is never written. It comes in two parts:
//   kFixed   the three images and their encodings, which do not depend on the instant: their sums are made
//            once for the three images and kept;
//   kMoving  the middle image and one of the two others warped by the flow so far, that flow, the mask and
//            the features of the block before, the instant: their sums go on top of the kept ones.
//
// A block goes down strips of the image in two groups. In each, two warps feed: the texture units sample the
// images (nets/drba/frames.h), two rows at a time, which they leave in a ring of shared memory. The others
// multiply: each makes eight outputs whole, and keeps in registers their weights for all the inputs. One row
// of the input in two serves two rows of outputs, and is read once for both.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <vector>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/kernels/conv/residual_parts.cuh"
#include "gpu/nvidia/kernels/count.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/kernels/texel.cuh"
#include "gpu/nvidia/nets/drba/frames.h"

namespace kirari::gpu::cuda::drba::assembly {

using conv_native::Acc;
using conv_native::Frag;
using resident::as_half2;
using resident::as_word;

// --- Geometry ---

enum class Part : std::uint8_t { kFixed, kMoving };

inline constexpr int kAcross = 15;               // finished outputs across a strip, of the sixteen of an mma
inline constexpr int kGroups = 2, kFeeders = 2;  // of a block; per group
// Shared memory. A row of the input of a strip, 32 points of 64 channels: the points of a same parity
// together, by eighths of channels. Half a line of 128 bytes between the two parities: the lanes of a feeder,
// a point each, then never meet on a bank.
inline constexpr int kEights = 8, kPiece = 16 * 16, kParity = kEights * kPiece + 64, kRow = 2 * kParity;
inline constexpr int kBatch = 2 * kRow, kRing = 3;  // two rows; batches of a group

// Cout: the outputs of a slice.
template <int Cout>
struct Shape {
  static constexpr int kMultipliers = Cout / 8;  // of a group
  static constexpr int kWarps = kGroups * (kFeeders + kMultipliers), kThreads = kWarps * 32;
  static constexpr int kCounts = kGroups * kRing * kBatch, kShared = kCounts + kGroups * kRing * 8;
  static_assert(kShared <= 64 * 1024);  // of an RTX 20
};
// The weights of a warp: those of sixteen inputs at a tap take two words, those of the last eight one.
template <Part P>
struct Inputs {
  static constexpr int kSixteens = P == Part::kFixed ? 4 : 3;  // of the input
  static constexpr bool kLast = P == Part::kMoving;            // eight more
  static constexpr int kWords = 9 * (2 * kSixteens + (kLast ? 1 : 0)), kLoads = (kWords + 3) / 4;
};

// --- Parameters ---

// What the block before gives, at half of the size of the input: two flows of two halves per texel, in pixels
// of its own, eight features, the mask before its sigmoid.
struct Tables {
  const uint2* flow = nullptr;
  const uint4* features = nullptr;
  const __half* mask = nullptr;
  int height = 0, width = 0;
};

struct Params {
  Image image[3];
  float spread = 1.F;  // kFixed: the texels of an encoding per point
  Tables tables;       // kMoving
  // The instant, from the first image, 0, to the last one, 1: the one warped with the middle image is the
  // first before ½, the last from there.
  const __half* time = nullptr;
  uint2* fixed = nullptr;       // the sums of the fixed part (kept_at)
  char* out = nullptr;          // kMoving: halves by pixel
  int pixel = 0;                // bytes from a pixel of out to the next
  int oh = 0, ow = 0;           // of the output; the input has twice as many
  const uint4* w = nullptr;     // pack
  const float* bias = nullptr;  // kFixed
  float slope = 1.F;            // of the activation, for negative sums; at most 1
  unsigned zero = 0;            // always: the compiler does not know it
};

__host__ __device__ constexpr int strips(int width) {
  return (width + kAcross - 1) / kAcross;
}
// The place in the kept sums, by thirty-two lanes of two words, of a tile of eight outputs: for each row of a
// strip, those of the sixteen outputs of an mma. tiles: of a slice.
__host__ __device__ constexpr unsigned kept_at(int slice, int strip, int y, int tile, int strips, int rows,
                                               int tiles) {
  return static_cast<unsigned>((((slice * strips + strip) * rows + y) * tiles + tile) * 32);
}

// --- What a point is made of ---

// The channels of the input in the order the feeders leave them, by eighths; −1: nothing. The input has the
// channels of kernels/spec/drba_fused.h. pack() reads this too.
struct Channel {
  int from = -1;
  float scale = 1.F;  // value = stored · scale
};
__host__ inline Channel fixed_channel(int c) {
  const int eight = c / 8, i = c % 8;
  const auto encoding = [&](int image, int half) { return Channel{9 + 16 * image + 8 * half + i}; };
  const auto colours = [&](int first, int second) {
    const int k = i % 4, from = i < 4 ? first : second;
    return k == 3 || from < 0 ? Channel{} : Channel{from + k};
  };
  switch (eight) {
    case 0:
      return encoding(0, 0);
    case 1:
      return encoding(0, 1);
    case 2:
      return encoding(1, 0);
    case 3:
      return colours(0, -1);
    case 4:
      return encoding(2, 0);
    case 5:
      return encoding(2, 1);
    case 6:
      return encoding(1, 1);
    default:
      return colours(6, 3);
  }
}

__host__ inline Channel moving_channel(int c) {
  // The tables are interpolated by whole numbers: see Feeder::blend.
  constexpr float kSixteenth = 1.F / 16.F, kFlow = 2.F * kSixteenth;
  const int i = c % 8;
  // A warped image's three colours, then two components of the flow.
  const auto image = [&](int colours, int flow) {
    return i < 3 ? Channel{colours + i} : i == 4 || i == 5 ? Channel{flow + i - 4, kFlow} : Channel{};
  };
  switch (c / 8) {
    case 0:
    case 1:
      return {63 + c};
    case 2:
      return image(57, 105);
    case 3:
      return {97 + i, kSixteenth};
    case 4:
    case 5:
      return {79 + c - 32};
    case 6:
      return i == 6 ? Channel{96, kSixteenth} : i == 7 ? Channel{95} : image(60, 107);
    default:
      return {};
  }
}

__host__ inline Channel channel(Part part, int c) {
  return part == Part::kFixed ? fixed_channel(c) : moving_channel(c);
}

// --- Feeders ---

// The part of the work of a group: the rows [first, end) of the output of a strip.
struct Segment {
  int strip, first, end;
};

// The batches of a group in shared memory. For each place, how many threads have left something there, and
// how many are done with it.
struct Ring {
  std::uint32_t base, counts;
  __device__ __forceinline__ static unsigned slot(int t) { return static_cast<unsigned>(t) % kRing; }
  __device__ __forceinline__ static int uses(int t) {
    return static_cast<int>(static_cast<unsigned>(t) / static_cast<unsigned>(kRing));
  }
  __device__ __forceinline__ std::uint32_t batch(int t) const { return base + slot(t) * kBatch; }
  __device__ __forceinline__ Count left(int t) const { return Count(counts + slot(t) * 8); }
  __device__ __forceinline__ Count taken(int t) const { return Count(counts + slot(t) * 8 + 4); }
};

// Side: which of the two feeders of a group. A lane has a column of the input, and goes down it by batches of
// two rows, 2b - 1 and 2b: they are between the rows b - 1 and b of the tables, which have half as many. In
// the same way, two lanes in a row are between the same two columns of the tables.
template <int Cout, Part P, int Side>
struct Feeder {
  using S = Shape<Cout>;
  static constexpr bool kFixed = P == Part::kFixed;
  const Params& p;
  const Ring ring;
  const int lane;

  // --- Textures ---

  // kMoving: the colours and the encoding of the middle image, or of the other one. kFixed: those of the
  // first image or of the last, then the colours and half of the encoding of the middle one.
  static constexpr int kWhole = 1 + kPairs, kHalf = kFixed ? 1 + kPairs / 2 : 0, kFetches = kWhole + kHalf;
  struct Textures {
    cudaTextureObject_t at[kFetches];
  };
  __device__ __forceinline__ Textures textures() const {
    const bool before = kFixed ? Side == 0 : __half2float(__ldg(p.time)) < .5F;
    Textures t;
#pragma unroll
    for (int k = 0; k < kWhole; ++k) {
      const auto of = [&](const Image& image) {
        return k == 0 ? image.colours : image.encoding[k == 0 ? 0 : k - 1];
      };
      if constexpr (!kFixed && Side == 0)
        t.at[k] = of(p.image[1]);
      else if constexpr (kFixed)
        t.at[k] = of(p.image[2 * Side]);
      else
        t.at[k] = before ? of(p.image[0]) : of(p.image[2]);
    }
#pragma unroll
    for (int k = 0; k < kHalf; ++k)
      t.at[kWhole + k] =
          k == 0 ? p.image[1].colours : p.image[1].encoding[(k == 0 ? 0 : k - 1) + Side * kPairs / 2];
    return t;
  }

  // --- The tables of the block before ---

  // What a feeder reads there: the flow towards its image, then the features for the first one, the mask for
  // the second.
  static constexpr int kMore = kFixed ? 0 : Side == 0 ? 4 : 1;
  // A row of them at the column of the lane, times 4.
  struct Line {
    float flow[2];
    std::uint32_t more[4];
  };
  // The texels it is made of: the nearest column, the other one.
  struct Asked {
    std::uint32_t flow[2];
    uint4 more[2];
  };
  __device__ __forceinline__ static int clamped(int v, int count) { return min(max(v, 0), count - 1); }
  __device__ __forceinline__ Asked ask(int x, int y) const {
    Asked a{};
    if constexpr (!kFixed) {
      const int after = (x + 1) >> 1, row = clamped(y, p.tables.height) * p.tables.width;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int at = row + clamped((x & 1) == i ? after : after - 1, p.tables.width);
        a.flow[i] = __ldg(reinterpret_cast<const std::uint32_t*>(p.tables.flow) + 2 * at + Side);
        if constexpr (Side == 0)
          a.more[i] = __ldg(p.tables.features + at);
        else
          a.more[i].x = __ldg(reinterpret_cast<const unsigned short*>(p.tables.mask) + at);
      }
    }
    return a;
  }
  __device__ __forceinline__ static std::uint32_t blend(std::uint32_t near, std::uint32_t far) {
    return as_word(__hfma2(__float2half2_rn(3.F), as_half2(near), as_half2(far)));
  }
  __device__ __forceinline__ static Line line(const Asked& a) {
    Line l{};
    if constexpr (!kFixed) {
      const float2 near = ptx::unpack_half2(a.flow[0]), far = ptx::unpack_half2(a.flow[1]);
      l.flow[0] = fmaf(3.F, near.x, far.x);
      l.flow[1] = fmaf(3.F, near.y, far.y);
      const std::uint32_t n[4] = {a.more[0].x, a.more[0].y, a.more[0].z, a.more[0].w},
                          f[4] = {a.more[1].x, a.more[1].y, a.more[1].z, a.more[1].w};
#pragma unroll
      for (int i = 0; i < kMore; ++i) l.more[i] = blend(n[i], f[i]);
    }
    return l;
  }

  // --- A batch of fetches ---

  // What the points of a batch have besides what the textures give: the flow, times 16 / 2, and the rest of
  // the tables, times 16.
  struct Beside {
    std::uint32_t flow[2], more[2][4];
  };
  struct Aim {
    float x[2], y[2];
    Beside beside;
  };
  __device__ __forceinline__ Aim aim(int x, int b, const Line& up, const Line& down) const {
    Aim a{};
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      a.x[r] = static_cast<float>(x) + .5F;
      a.y[r] = static_cast<float>(2 * b - 1 + r) + .5F;
      if constexpr (!kFixed) {
        const Line &near = r == 0 ? up : down, &far = r == 0 ? down : up;
        const float flow[2] = {fmaf(3.F, near.flow[0], far.flow[0]), fmaf(3.F, near.flow[1], far.flow[1])};
        a.x[r] = fmaf(flow[0], .125F, a.x[r]);
        a.y[r] = fmaf(flow[1], .125F, a.y[r]);
        a.beside.flow[r] = as_word(__floats2half2_rn(flow[0], flow[1]));
#pragma unroll
        for (int i = 0; i < kMore; ++i) a.beside.more[r][i] = blend(near.more[i], far.more[i]);
      }
    }
    return a;
  }
  struct Flight {
    Texel of[2][kFetches];
  };
  __device__ __forceinline__ void leave(const Aim& a, const Textures& from, Flight& f) const {
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int k = 0; k < kFetches; ++k) {
        // The first block reads means of four points of the encodings: the corner they share.
        const bool wide = kFixed && k != 0 && k != kWhole;
        f.of[r][k] = texel(from.at[k], wide ? a.x[r] * p.spread : a.x[r], wide ? a.y[r] * p.spread : a.y[r]);
      }
  }
  struct Points {
    uint4 v[2][4];
  };
  __device__ __forceinline__ Points points(const Flight& f, const Beside& beside, std::uint32_t time) const {
    Points to;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const Texel(&t)[kFetches] = f.of[r];
      const auto four = [&](int k) {
        return make_uint4(t[k].pair(0), t[k + 1].pair(0), t[k + 2].pair(0), t[k + 3].pair(0));
      };
      to.v[r][0] = four(1);
      to.v[r][1] = four(5);
      if constexpr (kFixed) {
        to.v[r][2] = four(kWhole + 1);
        to.v[r][3] = make_uint4(t[0].pair(0), t[0].pair(1), t[kWhole].pair(0), t[kWhole].pair(1));
      } else {
        const std::uint32_t (&more)[4] = beside.more[r];
        to.v[r][2] = make_uint4(t[0].pair(0), t[0].pair(1), beside.flow[r], Side == 0 ? 0U : more[0] | time);
        to.v[r][3] = make_uint4(more[0], more[1], more[2], more[3]);
      }
    }
    return to;
  }

  // --- Descent ---

  // The points of the batch b go to the place t of the ring; zeros above the image and on its left.
  __device__ __forceinline__ void put(int t, int b, int x, const Points& points) const {
    ring.taken(t).wait(Ring::uses(t) * (S::kMultipliers * 32));
    const std::uint32_t to = ring.batch(t) + static_cast<std::uint32_t>((lane & 1) * kParity +
                                                                        (lane >> 1) * 16 + Side * 4 * kPiece);
    constexpr int kGiven = kFixed || Side == 0 ? 4 : 3;
    const auto store = [&](int r, int k, uint4 v) {
      ptx::sts128(to + static_cast<std::uint32_t>(r * kRow + k * kPiece), v);
    };
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int k = 0; k < kGiven; ++k) store(r, k, points.v[r][k]);
    if (x - lane < 0 || b == 0) {
#pragma unroll
      for (int r = 0; r < 2; ++r)
        if (x < 0 || (b == 0 && r == 0))
#pragma unroll
          for (int k = 0; k < kGiven; ++k) store(r, k, make_uint4(0U, 0U, 0U, 0U));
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
  // The positions wait for the points, through a parameter that is always zero: a batch leaves in the
  // registers of the one before.
  __device__ __forceinline__ void hold(Aim& a, const Points& points) const {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      a.x[r] = __uint_as_float(__float_as_uint(a.x[r]) ^ ((points.v[r][0].x ^ points.v[r][1].x) & p.zero));
      a.y[r] = __uint_as_float(__float_as_uint(a.y[r]) ^ ((points.v[r][0].w ^ points.v[r][1].w) & p.zero));
    }
  }

  // The batches first to end of a segment, the last for one row; t: how many the ring has seen.
  __device__ __forceinline__ void descend(const Segment& s, int& t, const Textures& from,
                                          std::uint32_t time) const {
    const int x = 2 * kAcross * s.strip - 1 + lane;
    Line up = line(ask(x, s.first - 1)), down = line(ask(x, s.first));
    Aim now = aim(x, s.first, up, down);
    Flight flight;
    leave(now, from, flight);
    Beside beside = now.beside;
    Asked asked = ask(x, s.first + 1);
#pragma unroll 1
    for (int b = s.first;; ++b, ++t) {
      up = down;
      down = line(asked);
      Aim next = aim(x, b + 1, up, down);
      apart(b);
      const Points arrived = points(flight, beside, time);
      if (b == s.end) {
        put(t, b, x, arrived);
        ++t;
        return;
      }
      hold(next, arrived);
      leave(next, from, flight);
      beside = next.beside;
      asked = ask(x, b + 2);
      put(t, b, x, arrived);
      apart(b);
    }
  }
};

// --- Multipliers ---

template <int Cout, Part P, Acc A>
struct Multiplier {
  using S = Shape<Cout>;
  using I = Inputs<P>;
  const Params& p;
  const Ring ring;
  const int lane, tile;  // of the slice, by eights of outputs

  // By sixteens of inputs, then by taps.
  struct Held {
    uint2 wide[I::kSixteens][9];
    std::uint32_t last[9];
  };
  __device__ __forceinline__ void weights(Held& w) const {
    const uint4* const from =
        p.w + ((static_cast<int>(blockIdx.y) * S::kMultipliers + tile) * I::kLoads * 32 + lane);
#pragma unroll
    for (int n = 0; n < I::kLoads; ++n) {
      const uint4 v = __ldg(from + n * 32);
      const std::uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int at = 4 * n + i, wide = 18 * I::kSixteens;
        if (at < wide)
          (at % 2 == 0 ? w.wide[at / 18][at / 2 % 9].x : w.wide[at / 18][at / 2 % 9].y) = words[i];
        else if (at < I::kWords)
          w.last[at - wide] = words[i];
      }
    }
  }

  // The sums of a row of outputs: those that the columns 2x - 1 and 2x of the input make of the output x of
  // the strip, and those that the columns 2x + 1 make of it, one place further.
  struct Sums {
    Frag<A> own, after;
    __device__ __forceinline__ void clear() {
      own.clear();
      after.clear();
    }
    __device__ __forceinline__ void promote() {
      own.promote();
      after.promote();
    }
  };
  // The products of a row of the input, at `at` in the ring, for the row of outputs `up` where it is the row
  // Up of the taps, and for `down` where it is their row Down. -1: none.
  template <int Up, int Down>
  __device__ __forceinline__ void row(const Held& w, std::uint32_t at, Sums& up, Sums& down) const {
    const std::uint32_t mine = at + static_cast<std::uint32_t>((lane & 15) * 16);
    const auto add = [&](Sums& to, const auto& beside, const auto& on, int k, int dy) {
      const auto one = [&](Frag<A>& sum, const auto& in, int dx) {
        if constexpr (sizeof(in) == 16)
          sum.mma(in, w.wide[k][3 * dy + dx].x, w.wide[k][3 * dy + dx].y);
        else
          sum.mma(in, w.last[3 * dy + dx]);
      };
      one(to.own, beside, 0);
      one(to.own, on, 1);
      one(to.after, beside, 2);
    };
    const auto both = [&](const auto& beside, const auto& on, int k) {
      if constexpr (Up >= 0) add(up, beside, on, k, Up);
      if constexpr (Down >= 0) add(down, beside, on, k, Down);
    };
#pragma unroll
    for (int k = 0; k < I::kSixteens; ++k) {
      const std::uint32_t from = mine + static_cast<std::uint32_t>((2 * k + (lane >> 4)) * kPiece);
      std::uint32_t beside[4], on[4];
      ptx::ldmatrix4(beside, from);
      ptx::ldmatrix4(on, from + kParity);
      both(beside, on, k);
    }
    if constexpr (I::kLast) {
      const std::uint32_t from = mine + static_cast<std::uint32_t>(2 * I::kSixteens * kPiece);
      std::uint32_t beside[2], on[2];
      ptx::ldmatrix2(beside, from);
      ptx::ldmatrix2(on, from + kParity);
      both(beside, on, 0);
    }
    if constexpr (Up >= 0) up.promote();
    if constexpr (Down >= 0) down.promote();
  }

  __device__ __forceinline__ uint2* kept(int strip, int y) const {
    const int slice = static_cast<int>(blockIdx.y);
    return p.fixed + kept_at(slice, strip, y, tile, strips(p.ow), p.oh, S::kMultipliers) + lane;
  }
  __device__ __forceinline__ void store(const Sums& s, const Segment& of, int y, uint2 start) const {
    // The sixteenth output, in the last lanes of the second half, is not finished.
    const float2 own[2] = {s.own.pair(0), s.own.pair(1)}, after[2] = {s.after.pair(0), s.after.pair(1)};
    const int next = (lane + 4) & 31;
    const float2 low = {__shfl_sync(0xffffffffU, after[0].x, next),
                        __shfl_sync(0xffffffffU, after[0].y, next)},
                 high = {__shfl_sync(0xffffffffU, after[1].x, next),
                         __shfl_sync(0xffffffffU, after[1].y, next)};
    const float2 from[2] = {ptx::unpack_half2(start.x), ptx::unpack_half2(start.y)};
    const float2 v[2] = {{own[0].x + (lane < 28 ? low.x : high.x) + from[0].x,
                          own[0].y + (lane < 28 ? low.y : high.y) + from[0].y},
                         {own[1].x + high.x + from[1].x, own[1].y + high.y + from[1].y}};
    if constexpr (P == Part::kFixed) {
      *kept(of.strip, y) = {as_word(__floats2half2_rn(v[0].x, v[0].y)),
                            as_word(__floats2half2_rn(v[1].x, v[1].y))};
    } else {
      const int x = of.strip * kAcross + (lane >> 2);
      char* const to = p.out + static_cast<long>(y * p.ow + x) * p.pixel +
                       (static_cast<int>(blockIdx.y) * S::kMultipliers + tile) * 16 + (lane & 3) * 4;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        if (x + 8 * h >= p.ow || (h == 1 && lane >= 28)) continue;
        *reinterpret_cast<std::uint32_t*>(to + h * 8 * p.pixel) =
            as_word(__floats2half2_rn(fmaxf(v[h].x, p.slope * v[h].x), fmaxf(v[h].y, p.slope * v[h].y)));
      }
    }
  }

  __device__ __forceinline__ void descend(const Segment& s, int& t, const Held& w, uint2 bias) const {
    Sums up, down;
    up.clear();
    uint2 start = bias, ahead = bias;
    if constexpr (P == Part::kMoving) ahead = __ldg(kept(s.strip, s.first));
#pragma unroll 1
    for (int b = s.first;; ++b, ++t) {
      ring.left(t).wait((Ring::uses(t) + 1) * (kFeeders * 32));
      const std::uint32_t at = ring.batch(t);
      down.clear();
      if (b == s.first)
        row<-1, 0>(w, at, up, down);
      else if (b == s.end)
        row<2, -1>(w, at, up, down);
      else
        row<2, 0>(w, at, up, down);
      if (b != s.end) row<-1, 1>(w, at + kRow, up, down);
      ring.taken(t).done();
      if (b != s.first) store(up, s, b - 1, start);
      if (b == s.end) break;
      if constexpr (P == Part::kMoving) {
        start = ahead;
        ahead = __ldg(kept(s.strip, min(b + 1, s.end - 1)));
      }
      up = down;
    }
    ++t;
  }
};

// --- Entry ---

// blockIdx.y: the slice of Cout outputs.
template <int Cout, Part P, Acc A>
__global__ void __launch_bounds__(Shape<Cout>::kThreads, 1) glue(const Params p) {
  using S = Shape<Cout>;
  extern __shared__ __align__(128) unsigned char raw[];
  const std::uint32_t base = ptx::smem_u32(raw);
  const int thread = static_cast<int>(threadIdx.x), warp = thread >> 5, lane = thread & 31;
  const int group = warp % kGroups, rank = warp / kGroups;  // the feeders, then the multipliers
  if (thread < kGroups * kRing)
    resident::sts64(base + S::kCounts + static_cast<std::uint32_t>(thread * 8), 0U, 0U);
  __syncthreads();
  const Ring ring{base + static_cast<std::uint32_t>(group * kRing * kBatch),
                  base + S::kCounts + static_cast<std::uint32_t>(group * kRing * 8)};

  // The rows of the strips, one strip after the other, shared between the groups of the launch.
  const unsigned rows = static_cast<unsigned>(p.oh), all = rows * static_cast<unsigned>(strips(p.ow));
  const unsigned sharers = gridDim.x * kGroups, at = blockIdx.x * kGroups + static_cast<unsigned>(group);
  const unsigned from = at * all / sharers, to = (at + 1) * all / sharers;
  const auto segments = [&](const auto& each) {
    int t = 0;
#pragma unroll 1
    for (unsigned u = from; u < to;) {
      const unsigned strip = u / rows, first = u - strip * rows, count = umin(rows - first, to - u);
      each(Segment{static_cast<int>(strip), static_cast<int>(first), static_cast<int>(first + count)}, t);
      u += count;
    }
  };
  const auto feed = [&](const auto& feeder) {
    const auto textures = feeder.textures();
    const std::uint32_t time =
        P == Part::kFixed ? 0U : ptx::half2_bits(0.F, 2.F * __half2float(__ldg(p.time))) & 0xffff0000U;
    segments([&](const Segment& s, int& t) { feeder.descend(s, t, textures, time); });
  };
  if (rank == 0) {
    feed(Feeder<Cout, P, 0>{p, ring, lane});
  } else if (rank == 1) {
    feed(Feeder<Cout, P, 1>{p, ring, lane});
  } else {
    const Multiplier<Cout, P, A> multiplier{p, ring, lane, rank - kFeeders};
    typename Multiplier<Cout, P, A>::Held w;
    multiplier.weights(w);
    uint2 bias{};
    if constexpr (P == Part::kFixed) {
      const float2 b = __ldg(reinterpret_cast<const float2*>(p.bias + blockIdx.y * Cout +
                                                             (rank - kFeeders) * 8 + (lane & 3) * 2));
      bias.x = bias.y = ptx::half2_bits(b.x, b.y);
    }
    segments([&](const Segment& s, int& t) { multiplier.descend(s, t, w, bias); });
  }
}

// --- Weights ---

// Those of a convolution in the order of the registers of its multipliers, by slices of outputs.
// weight(output, tap, channel of the input).
template <int Cout, Part P, class Weight>
std::vector<std::uint32_t> pack(int outputs, const Weight& weight) {
  using S = Shape<Cout>;
  using I = Inputs<P>;
  constexpr int kWide = 18 * I::kSixteens;
  std::vector<std::uint32_t> to;
  to.reserve(static_cast<std::size_t>(outputs / 8 * I::kLoads * 32 * 4));
  for (int tile = 0; tile < outputs / 8; ++tile)
    for (int n = 0; n < I::kLoads; ++n)
      for (int lane = 0; lane < 32; ++lane)
        for (int i = 0; i < 4; ++i) {
          const int at = 4 * n + i, t = lane % 4, output = tile * 8 + lane / 4;
          const int tap = at < kWide ? at / 2 % 9 : at - kWide;
          const int c = at < kWide ? at / 18 * 16 + 2 * t + at % 2 * 8 : I::kSixteens * 16 + 2 * t;
          const auto half = [&](int input) -> std::uint32_t {
            const Channel of = channel(P, input);
            return at >= I::kWords || of.from < 0
                       ? 0U
                       : __half_as_ushort(__float2half_rn(weight(output, tap, of.from) * of.scale));
          };
          to.push_back(half(c) | half(c + 1) << 16U);
        }
  static_assert(S::kMultipliers * 8 == Cout);
  return to;
}

}  // namespace kirari::gpu::cuda::drba::assembly
