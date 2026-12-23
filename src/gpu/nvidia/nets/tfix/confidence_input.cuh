// The input of TemporalFix's confidence head (docs/temporalfix.md), for the supports of a launch: what a
// support, moved by the flow of the last block, looks like next to the middle frame, at half the size of the
// network's image.
//
// A warp goes down a strip of 32 columns, one per lane, the 28 in the middle its own. Its step n takes the
// flow of the row n, averages that of the row n - 2, adds up the pixels of the row n - 2 that the step before
// asked for, moved by the flows of the rows around them, which completes the blur of the row n - 3, writes
// this row, then asks for the traits of the row n - 2 and for the pixels of the row n - 1. Between two lanes,
// the values go through shared memory.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/residual_parts.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/kernels/texel.cuh"
#include "gpu/nvidia/nets/tfix/confidence.h"
#include "gpu/nvidia/nets/tfix/flow.cuh"
#include "gpu/nvidia/nets/tfix/window.h"

namespace kirari::gpu::cuda::tfix::input {

using resident::as_half2;
using resident::as_word;
using residual::inverse;
using residual::over;

inline constexpr int kSide = 2, kUseful = 32 - 2 * kSide;  // columns of a strip
inline constexpr int kWarps = 16, kThreads = kWarps * 32;
// What the lanes of a warp exchange at once, sixteen bytes each. The lanes of the ends read the free places
// next to it: nothing of what they make of that is kept.
inline constexpr int kLine = (kSide + 32 + kSide) * 16;
inline constexpr int kLines = 2 * kLine;  // of a warp: a flow, then sums of pixels
inline constexpr int kShared = kWarps * kLines;
inline constexpr int kBefore = 2, kAfter = 3;  // steps before the first row of a warp, and after its last one
inline constexpr float kFar = -1.e6F;          // a position where a texture has only zeros

struct Params {
  const Frame* frames = nullptr;  // of the window
  int first = 0, supports = 1;    // of the launch
  LastFlow flow;                  // of the size of the output
  Planes to;
  int strips = 0, each = 0, more = 0;  // each: rows of a warp; the first `more` have another one
  unsigned by_height = 0, by_strips = 0;
};
inline void cut(Params& p, int blocks) {
  p.strips = (p.flow.width + 2 + kUseful - 1) / kUseful;  // a column of zeros on each side
  const int rows = p.supports * p.strips * p.flow.height, warps = blocks * kWarps;
  p.each = rows / warps;
  p.more = rows % warps;
  p.by_height = inverse(p.flow.height);
  p.by_strips = inverse(p.strips);
}

// What the five values around a point weigh once they are enlarged twice, then blurred on six pixels: less on
// the side of the image's border, where pixels are missing. `before` and `after`: 1/32, or 0 at the border.
struct Taps {
  float before, after;
};
__device__ __forceinline__ Taps taps(int point, int points) {
  return {point > 0 ? 1.F / 32 : 0.F, point < points - 1 ? 1.F / 32 : 0.F};
}
__device__ __forceinline__ Three weighed(const Taps& t, const Three& a, const Three& b, const Three& c,
                                         const Three& d, const Three& e) {
  const float first = .25F * t.before, second = fmaf(4.5F, t.before, 2.5F / 32),
              third = fmaf(1.25F, t.before + t.after, 15.F / 32), fourth = fmaf(4.5F, t.after, 2.5F / 32),
              fifth = .25F * t.after;
  return fma(first, a, fma(second, b, fma(third, c, fma(fourth, d, fifth * e))));
}

// The colours of the two pixels of a lane on a row: red and green of each, then the two blues.
struct Colours {
  __half2 left, right, blues;
};
__device__ __forceinline__ Colours operator+(const Colours& a, const Colours& b) {
  return {__hadd2(a.left, b.left), __hadd2(a.right, b.right), __hadd2(a.blues, b.blues)};
}
__device__ __forceinline__ Colours fma(float k, const Colours& a, const Colours& b) {
  const __half2 f = __float2half2_rn(k);
  return {__hfma2(f, a.left, b.left), __hfma2(f, a.right, b.right), __hfma2(f, a.blues, b.blues)};
}

struct Warp {
  const Params& p;
  const std::uint32_t line;  // of this warp, the sixteen bytes of this lane
  const int lane;

  // --- A strip ---

  // Where a lane is in its strip, and where it reads.
  struct Place {
    cudaTextureObject_t image, traits[2];
    Column flow;
    bool in, mine;  // whether its column is one of the image, and whether to write it
    float here;     // where its point is in the textures; its two pixels are ½ around twice this
    Taps across;
  };
  __device__ __forceinline__ Place place(int k, int strip) const {
    const Frame* const frame = p.frames + frame_of(p.first + k);
    const int x = strip * kUseful - 1 - kSide + lane;
    const bool in = resident::within(x, p.flow.width);
    return {.image = __ldg(&frame->image),
            .traits = {__ldg(&frame->levels[1].traits[0]), __ldg(&frame->levels[1].traits[1])},
            .flow = Column(p.flow, p.first + k, x),
            .in = in,
            .mine = lane >= kSide && lane < kSide + kUseful && x <= p.flow.width,
            .here = in ? x + .5F : kFar,
            .across = taps(x, p.flow.width)};
  }

  // What a row leaves to the ones after it.
  struct State {
    int above;                      // the row of the table that `rows` begins with
    Three rows[2];                  // the two around the current one
    std::uint32_t given;            // of the next row
    Three before[4];                // the flow averaged along the four last rows
    float2 now[2], last[2];         // twice the flow at the two columns of pixels, of the two last rows
    Three mean;                     // the averaged flow of the last row that has one
    Texel pixels[2][2], traits[2];  // asked: by rows, by columns
    Colours half, less;             // of the blur, what the rows still to come miss
    uint4 centre;                   // the middle frame, where the next row goes
  };

  // The flow of the row n, and that of the lanes around: its average along the row, twice its value at the
  // two pixels of a lane.
  struct Row {
    Three mean;
    float2 pixels[2];
  };
  __device__ __forceinline__ Row flow_of(int n, const Place& at, State& z) const {
    const Between down = between(n, p.flow.height, p.flow.down, p.flow.table_height);
    if (down.before > z.above) {
      ++z.above;
      z.rows[0] = z.rows[1];
      z.rows[1] = at.flow.value(at.flow.ask<uint2>(p.flow, z.above + 1));
    }
    const float2 f = ptx::unpack_half2(z.given);
    z.given = at.flow.ask_given(p.flow, n + 1);
    Three v = mix(down.t, z.rows[0], z.rows[1]);
    v.x += f.x;
    v.y += f.y;
    ptx::sts128(line, make_uint4(__float_as_uint(v.x), __float_as_uint(v.y), __float_as_uint(v.z), 0U));
    __syncwarp();
    const auto neighbour = [&](int d) {
      const uint4 w = ptx::lds128(line + static_cast<std::uint32_t>(d * 16));
      return Three{__uint_as_float(w.x), __uint_as_float(w.y), __uint_as_float(w.z)};
    };
    const Three a = neighbour(-2), b = neighbour(-1), c = neighbour(1), d = neighbour(2);
    return {weighed(at.across, a, b, v, c, d),
            {{fmaf(.5F, b.x, 1.5F * v.x), fmaf(.5F, b.y, 1.5F * v.y)},
             {fmaf(.5F, c.x, 1.5F * v.x), fmaf(.5F, c.y, 1.5F * v.y)}}};
  }

  // --- The blur ---

  __device__ __forceinline__ static Colours colours(const Texel (&row)[2]) {
    return {as_half2(row[0].pair(0)), as_half2(row[1].pair(0)),
            as_half2(__byte_perm(row[0].pair(1), row[1].pair(1), 0x5410))};
  }
  // The colours of the point of a lane, red and green then blue: the rows of pixels that came last are the
  // two last ones of its six.
  __device__ __forceinline__ void blurred(State& z, __half2 (&point)[2]) const {
    const Colours first = colours(z.pixels[0]), second = colours(z.pixels[1]);
    const Colours done = z.half + fma(5.F, first, second);
    z.half = fma(10.F, first + second, z.less);
    z.less = fma(5.F, second, first);
    // The same along the row: what the pixels of a lane count for in the next lane, and in the one before.
    const auto five = [](__half2 a, __half2 b) { return as_word(__hfma2(__float2half2_rn(5.F), a, b)); };
    const __half2 swapped = as_half2(__byte_perm(as_word(done.blues), 0U, 0x1032));
    const std::uint32_t blues = five(swapped, done.blues), mail = line + kLine;
    ptx::sts128(mail, make_uint4(five(done.right, done.left), blues, blues, five(done.left, done.right)));
    __syncwarp();
    const uint2 before = resident::lds64_words(mail - 16U), after = resident::lds64_words(mail + 24U);
    const __half2 ten = __float2half2_rn(10.F), scale = __float2half2_rn(1.F / 1024);
    point[0] = __hmul2(
        __hfma2(ten, __hadd2(done.left, done.right), __hadd2(as_half2(before.x), as_half2(after.y))), scale);
    point[1] = __hmul2(
        __hfma2(ten, __hadd2(done.blues, swapped), __hadd2(as_half2(before.y), as_half2(after.x >> 16U))),
        scale);
  }

  // --- The output ---

  // `to`: the bytes that come before the point in the planes of the supports, of sixteen bytes per point.
  __device__ __forceinline__ void write(const Place& at, const State& z, const __half2 (&point)[2],
                                        unsigned to) const {
    const std::uint32_t first = z.traits[0].pair(0), second = z.traits[1].pair(0);
    const auto apart = [](__half2 a, std::uint32_t b) { return as_word(__habs2(__hsub2(a, as_half2(b)))); };
    const float norm = ptx::sqrt_fast(fmaf(z.mean.x, z.mean.x, z.mean.y * z.mean.y));
    const std::uint32_t tail = ptx::half2_bits(z.mean.x, z.mean.z),
                        down_norm = ptx::half2_bits(z.mean.y, norm);
    const std::uint32_t reds = apart(point[0], z.centre.x), blue = apart(point[1], z.centre.y);
    if (at.mine) {
      const std::uint32_t keep = at.in ? ~0U : 0U;
      *reinterpret_cast<uint4*>(p.to.moved + to) =
          make_uint4(as_word(point[0]) & keep, __byte_perm(as_word(point[1]), down_norm, 0x5410) & keep,
                     first & keep, second & keep);
      *reinterpret_cast<uint4*>(p.to.apart + to) =
          make_uint4(reds & keep, __byte_perm(blue, down_norm, 0x7610) & keep,
                     apart(as_half2(first), z.centre.z) & keep, apart(as_half2(second), z.centre.w) & keep);
      *reinterpret_cast<std::uint32_t*>(p.to.tail + to / 4) = tail & keep;
    }
  }

  // The traits of the row m, moved by its averaged flow; the pixels of the row m + 1, two rows of them, moved
  // by the flow between the rows around: `next` is that of the row m + 2.
  __device__ __forceinline__ void ask(int m, const Place& at, const Row& next, State& z) const {
    const float row = m + .5F;
    z.traits[0] = texel(at.traits[0], at.here + z.mean.x, row + z.mean.y);
    z.traits[1] = texel(at.traits[1], at.here + z.mean.x, row + z.mean.y);
    const float top = m + 1 >= 0 && m + 1 < p.flow.height ? 2.F * (m + 1) + .5F : kFar;
    const auto pixel = [&](int e, float y, float2 other) {
      return texel(at.image, fmaf(2.F, at.here, e - .5F) + fmaf(.25F, other.x, .75F * z.now[e].x),
                   y + fmaf(.25F, other.y, .75F * z.now[e].y));
    };
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      z.pixels[0][e] = pixel(e, top, z.last[e]);
      z.pixels[1][e] = pixel(e, top + 1.F, next.pixels[e]);
    }
  }

  __device__ __forceinline__ State start(const Place& at, int n) const {
    const __half2 none = __float2half2_rn(0.F);
    State z = {};
    z.above = between(n, p.flow.height, p.flow.down, p.flow.table_height).before;
    z.rows[0] = at.flow.value(at.flow.ask<uint2>(p.flow, z.above));
    z.rows[1] = at.flow.value(at.flow.ask<uint2>(p.flow, z.above + 1));
    z.given = at.flow.ask_given(p.flow, n);
    z.half = z.less = {none, none, none};
    return z;
  }

  // The rows from `from` to `end` of a strip of the support k of the launch.
  __device__ __forceinline__ void run(int k, int strip, int from, int end) const {
    const Place at = place(k, strip);
    // The first column of the planes is outside the image.
    const auto before = static_cast<unsigned>(k * p.to.next16);
    auto to = before + static_cast<unsigned>(from * p.to.row16) +
              static_cast<unsigned>(max(strip * kUseful - kSide + lane, 0) * 16);
    State z = start(at, from - kBefore);
#pragma unroll 1
    for (int n = from - kBefore; n < end + kAfter; ++n) {
      const Row now = flow_of(n, at, z);
      const int m = n - 2;
      const Three mean =
          weighed(taps(m, p.flow.height), z.before[3], z.before[2], z.before[1], z.before[0], now.mean);
      z.before[3] = z.before[2];
      z.before[2] = z.before[1];
      z.before[1] = z.before[0];
      z.before[0] = now.mean;
      __half2 point[2];
      blurred(z, point);
      if (n >= from + kAfter) {
        write(at, z, point, to);
        to += static_cast<unsigned>(p.to.row16);
      }
      if (n >= from + kAfter - 1 && n + 1 < end + kAfter)
        z.centre = __ldg(reinterpret_cast<const uint4*>(p.to.centre + (to - before)));
      z.mean = mean;
      ask(m, at, now, z);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        z.last[e] = z.now[e];
        z.now[e] = now.pixels[e];
      }
    }
  }
};

__global__ void __launch_bounds__(kThreads, 1) assemble(const Params p) {
  extern __shared__ __align__(128) unsigned char raw[];
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const Warp worker{p, ptx::smem_u32(raw) + static_cast<std::uint32_t>(warp * kLines + (kSide + lane) * 16),
                    lane};
  const int rank = static_cast<int>(blockIdx.x) * kWarps + warp;
  int from = rank * p.each + min(rank, p.more), left = p.each + (rank < p.more ? 1 : 0);
#pragma unroll 1
  while (left > 0) {
    const int strip = over(from, p.by_height), row = from - strip * p.flow.height,
              count = min(left, p.flow.height - row), support = over(strip, p.by_strips);
    worker.run(support, strip - support * p.strips, row, row + count);
    from += count;
    left -= count;
  }
}

}  // namespace kirari::gpu::cuda::tfix::input
