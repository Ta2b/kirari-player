// The 3×3 of the native SPAN's blocks by the resident Winograd (kernels/conv/winograd.cuh;
// docs/cuda-kernels.md): 24 products for eight pixels, against 48 for the vertical transform of
// nets/span/wino.cuh. Two kernels: a 3×3 with its ReLU, and the end of a block, its third 3×3 with (v + x) ·
// tanh(W1 · v + b1), whose 1×1 the same warps compute.
//
// The cells of a layer start one row above those of the layer it reads (Params::top): in the bands of
// nets/span/resident.cu, each layer then finishes one row before the one it reads, like the direct 3×3, not a
// cell.

#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <vector>

#include "gpu/nvidia/kernels/conv/winograd.cuh"
#include "gpu/nvidia/kernels/discard.cuh"
#include "gpu/nvidia/nets/span/native.cuh"

namespace kirari::gpu::cuda::span_native::resident {

using cuda::resident::lds64_words;
using cuda::resident::Ring;
using cuda::resident::Share;
using cuda::resident::share;
using winograd::Four;
using winograd::kCellH;
using winograd::kCellW;
using winograd::kHeight;
using winograd::kThreads;
using winograd::kWidth;
using winograd::Self;

// --- Parameters ---

struct Params : winograd::Params {  // in: NHWC, C halves per pixel
  const char* skip = nullptr;  // the gate's x; may be out: a tile reads its own pixels before it writes them
  char* out = nullptr;
  Ring skip_ring, out_ring;
  const uint4* w1 = nullptr;  // pack_gate
  const float* b1 = nullptr;
  Dead dead;  // what the launches before have finished with
};

__device__ __forceinline__ __half2 tanh2(__half2 v) {
  std::uint32_t r;
  asm("tanh.approx.f16x2 %0, %1;" : "=r"(r) : "r"(winograd::as_word(v)));
  return winograd::as_half2(r);
}
// (v + skip) · tanh(sum), by pairs of halves
__device__ __forceinline__ std::uint32_t close(std::uint32_t v, std::uint32_t skip, std::uint32_t sum) {
  using winograd::as_half2;
  return winograd::as_word(__hmul2(__hadd2(as_half2(v), as_half2(skip)), tanh2(as_half2(sum))));
}

// --- Convolution ---

template <int C>
struct Shape : winograd::Shape<C> {
  using S = winograd::Shape<C>;
  // Where the gate keeps, in the lines of a warp, the 16-byte piece c (those of the second cell follow those
  // of the first) of the pixel i of its cells: the eight pixels on distinct banks too.
  __host__ __device__ static constexpr std::uint32_t pixel(int i, int c) {
    if constexpr (C == 64)
      return static_cast<std::uint32_t>(i * S::kPlane + (c >> 3) * S::kLine + (((c ^ i) & 7) << 4));
    return static_cast<std::uint32_t>(c * S::kPlane + ((c + i) & 7) * 16);
  }
};

template <int C, bool Gate>
struct Block : winograd::Worker<C, Block<C, Gate>, Params> {
  using Base = winograd::Worker<C, Block<C, Gate>, Params>;
  using S = Shape<C>;
  using Base::base;
  using Base::kPieces;
  using Base::lane;
  using Base::p;
  using Base::raw;
  using Base::self;
  using Base::tid;
  using Base::turn_back;
  static constexpr bool kFree = !Gate;  // 2 % of the plain kernel's time, none of the gate's
  static constexpr bool kCloses = Gate;
  static constexpr int kSums = 2;
  // The gate's x waits in registers; at 64 channels, for want of them, in shared memory next to its pixels.
  static constexpr bool kHeld = C == 48;
  static constexpr int kBeside = 8;  // planes further

  uint2 beside[kHeld ? S::kInner : 1][2];
  uint4 ahead[2][2];  // the weights of the next two steps of the 1×1

  __device__ __forceinline__ Block(const Params& params, unsigned char* shared, int thread)
      : Base(params, shared, thread) {}

  __device__ __forceinline__ float2 ask_constants() const {
    if (tid >= C) return make_float2(0.F, 0.F);
    return make_float2(__ldg(p.bias + (Gate ? winograd::order(tid) : tid)), Gate ? __ldg(p.b1 + tid) : 0.F);
  }
  __device__ __forceinline__ void put_constants(float2 read) const {
    if (tid >= C) return;
    *reinterpret_cast<__half*>(raw + S::kBias + 2 * tid) = __float2half_rn(read.x);
    if constexpr (Gate)
      *reinterpret_cast<__half*>(raw + S::kBias + S::kLine + 2 * tid) = __float2half_rn(read.y);
  }
  __device__ __forceinline__ unsigned long row_at(Ring ring, int y) const {
    return static_cast<unsigned long>(ring.at(y)) * static_cast<unsigned>(p.fw * S::kLine);
  }
  __device__ __forceinline__ unsigned long pixel_at(Ring ring, int x, int y) const {
    return row_at(ring, y) + static_cast<unsigned>(x * S::kLine);
  }
  __device__ __forceinline__ const char* source(int x, int y, int piece) const {
    return p.in + pixel_at(p.in_ring, x, y) + 16 * piece;
  }
  __device__ __forceinline__ static Four entered(Four v) { return v; }
  // The copies of the input into the lines of winograd::Worker, of the columns first, even, to last − 1. The
  // rows of a ring are not at a regular distance: a lane goes along a row, where one address is enough. It
  // has 16 bytes of every column in one of the first four rows, of every other column in one of the last two.
  __device__ __forceinline__ void call(std::uint32_t v, int2 at, int first, int last, bool free) const {
    const winograd::Self me = self();
    const int piece = me.lane & 7;
    if (C != 64 && piece >= kPieces) return;
    const int x = at.x + winograd::kWidth / winograd::kWarps * me.warp,
              y = at.y - 1;  // of column 1, of row 0
    const auto along = [&](int r, int step, int next, bool inside) {
      const char* const from = source(x, y + r, piece);
      const std::uint32_t to = v + static_cast<std::uint32_t>(piece << 4);
      const bool row = inside || winograd::within(y + r, p.fh);
#pragma unroll
      for (int c = first; c < last; c += step)
        winograd::copy16(to + (next ? Base::park(me.warp, c + 1, r) : Base::park(me.warp, c, r)),
                         from + (c + next - 1) * S::kLine,
                         row && (inside || winograd::within(x + c + next - 1, p.fw)));
    };
    const auto copies = [&](bool inside) {
      along(me.lane >> 3, 1, 0, inside);
      along(4 + (me.lane >> 4), 2, me.lane >> 3 & 1, inside);
    };
    if (free)
      copies(true);
    else
      copies(false);
  }

  // --- Outputs ---
  __device__ __forceinline__ void leave(std::uint32_t m, int2 at) {
    if constexpr (Gate)
      prepare(m, at);
    else
      rectify(m, at);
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
    char* const column = p.out + static_cast<unsigned>(x * S::kLine + 8 * u);
    const auto store = [&](bool whole) {
#pragma unroll
      for (int k = 0; k < kCellH; ++k) {
        char* const to = column + row_at(p.out_ring, at.y + k);
        const bool written = whole || (at.y + k >= p.y0 && at.y + k < p.y1);
#pragma unroll
        for (int c = 0; c < kCellW; ++c)
          if (written && (whole || x + c < p.fw))
            *reinterpret_cast<uint2*>(to + c * S::kLine) =
                make_uint2(winograd::as_word(o[2 * k + c].a), winograd::as_word(o[2 * k + c].b));
      }
    };
    if (at.y >= p.y0 && at.y + kHeight <= p.y1 && at.x + kWidth <= p.fw)
      store(true);
    else
      store(false);
  }
  // The end of a block of SPAN: (v + x) · tanh(W1 · v + b1), in two steps. The sixteen pixels v of the warp
  // first go back through its own lines, and x comes in the background.
  __device__ __forceinline__ void prepare(std::uint32_t m, int2 at) {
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
        winograd::sts64(
            m + S::pixel(i, kPieces * (me.lane >> 4) + (u >> 1)) + static_cast<std::uint32_t>((u & 1) << 3),
            o[i]);
    if constexpr (!kHeld) {
      // Into planes whose sums have been read.
      const int row = me.lane >> 3, piece = me.lane & 7, x = at.x + 4 * me.warp, y = at.y + row;
      const char* const from = p.skip + pixel_at(p.skip_ring, x, y) + 16 * piece;
      const bool written = y >= p.y0 && y < p.y1;
#pragma unroll
      for (int k = 0; k < 4; ++k)
        winograd::copy16(m + S::pixel(2 * row + (k & 1), kPieces * (k >> 1) + piece) +
                             static_cast<std::uint32_t>(kBeside * S::kPlane),
                         from + k * S::kLine, written && x + k < p.fw);
      ptx::cp_async_commit();
    }
    ask(0);
    ask(1);
  }
  // The outputs of the 1×1 advance in two groups: the hyperbolic tangents of the first, as long as its
  // products, are taken during those of the second. A step: sixteen inputs for a group.
  static constexpr int kSteps = 2 * S::kInner, kFirst = S::kInner - 2;  // sixteens of outputs in the first
  __device__ __forceinline__ static constexpr int width(int step) { return step < S::kInner ? kFirst : 2; }
  __device__ __forceinline__ static constexpr int output(int step, int i) {
    return step < S::kInner ? i : kFirst + i;
  }
  // The weights of a step, asked for two steps ahead, those of the first two while the 3×3 goes on.
  __device__ __forceinline__ void ask(int step) {
    const uint4* const own = p.w1 + self().lane;
#pragma unroll
    for (int i = 0; i < width(step); ++i)
      ahead[step & 1][i] = __ldg(own + (step % S::kInner * S::kInner + output(step, i)) * 32);
  }
  __device__ __forceinline__ void close(std::uint32_t m, int2 at) {
    const Self me = self();
    const int lane = me.lane, g = lane >> 2, t = lane & 3;
    m += static_cast<std::uint32_t>(2 * me.warp * S::kLine);
    __syncwarp();
    std::uint32_t a[S::kInner][4];
#pragma unroll
    for (int k = 0; k < S::kInner; ++k)
      ldmatrix4(a[k], m + S::pixel(lane & 7, kPieces * (lane >> 3 & 1) + 2 * k + (lane >> 4)));
    const int x = at.x + 4 * me.warp + (g & 1), y = at.y + (g >> 1);
    char* const to = p.out + pixel_at(p.out_ring, x, y) + 8 * t;
    const bool written = y >= p.y0 && y < p.y1;
    Frag<Acc::kF16> d[S::kInner][2];
    const auto finish = [&](int np) {
      // The stores alone are conditional: branches around the whole computation would keep the pairs apart.
      uint2 done[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint2 skip;
        if constexpr (kHeld)
          skip = beside[np][h];
        else
          skip = lds64_words(m + S::pixel(g, kPieces * h + 2 * np + (t >> 1)) +
                             static_cast<std::uint32_t>(kBeside * S::kPlane + ((t & 1) << 3)));
        done[h] = make_uint2(resident::close(a[np][h], skip.x, d[np][0].r[h]),
                             resident::close(a[np][2 + h], skip.y, d[np][1].r[h]));
      }
#pragma unroll
      for (int h = 0; h < 2; ++h)
        if (written && x + 2 * h < p.fw) *reinterpret_cast<uint2*>(to + 32 * np + 2 * h * S::kLine) = done[h];
    };
#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
      const int k = step % S::kInner;
#pragma unroll
      for (int i = 0; i < width(step); ++i) {
        const int np = output(step, i);
        if (k == 0) {
          const uint2 b1 =
              lds64_words(base + S::kBias + S::kLine + static_cast<std::uint32_t>(32 * np + 8 * t));
          d[np][0].r[0] = d[np][0].r[1] = b1.x;
          d[np][1].r[0] = d[np][1].r[1] = b1.y;
        }
        d[np][0].mma(a[k], ahead[step & 1][i].x, ahead[step & 1][i].y);
        d[np][1].mma(a[k], ahead[step & 1][i].z, ahead[step & 1][i].w);
      }
      if (step + 2 < kSteps) ask(step + 2);
      if (!kHeld && step == S::kInner - 2) {
        ptx::cp_async_wait<0>();
        __syncwarp();
      }
      if (k == S::kInner - 1)
#pragma unroll
        for (int i = 0; i < width(step); ++i) finish(output(step, i));
    }
  }
};

// Throws: with what p.dead holds to throw away.
template <int C, bool Gate, int A, int B, bool Throws>
__global__ void __launch_bounds__(kThreads, 1) convolution(Params p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800  // sm_75 has neither cp.async nor the shared memory
  if constexpr (Throws) discard(p.dead);
  extern __shared__ __align__(128) unsigned char raw[];
  Block<C, Gate> block(p, raw, static_cast<int>(threadIdx.x));
  winograd::run<A, B>(block);
#endif
}

// The plans measured best on an AD104, among all of them.
inline constexpr int kPlans[2][2][2]{{{1113, 3334}, {1113, 3334}}, {{1112, 2224}, {1113, 3334}}};
template <int C, bool Gate>
inline constexpr Both<void(Params)> kConvolution{
    convolution<C, Gate, kPlans[Gate][C == 64][0], kPlans[Gate][C == 64][1], true>,
    convolution<C, Gate, kPlans[Gate][C == 64][0], kPlans[Gate][C == 64][1], false>};

// --- Weights ---

// The 3×3 weights [output][tap][input] of a block; the gate leaves its outputs in another order.
template <int C, bool Gate>
inline std::vector<std::uint32_t> pack(const std::uint16_t* w) {
  return winograd::pack<C>(
      [w](int o, int tap, int c) { return static_cast<std::uint32_t>(w[(o * 9 + tap) * C + c]); },
      [](int o) { return Gate ? winograd::order(o) : o; });
}

// The gate's 1×1 [output][input], its inputs in the order the convolution leaves them in.
template <int C>
inline std::vector<std::uint32_t> pack_gate(const std::uint16_t* w) {
  using winograd::order;
  std::vector<std::uint16_t> turned(static_cast<std::size_t>(C) * C);
  for (int o = 0; o < C; ++o)
    for (int i = 0; i < C; ++i) turned[o * C + i] = w[order(o) * C + order(i)];
  return span_native::pack(turned.data(), C, 1, C);
}

}  // namespace kirari::gpu::cuda::span_native::resident
