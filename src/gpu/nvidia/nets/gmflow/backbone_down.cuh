// The end of a residual block of GMFlow's backbone and the two convolutions of stride 2 that alone read it,
// the 3 × 3 that opens the next block and its 1 × 1 shortcut, in one launch (docs/cuda-kernels.md): what the
// end makes never goes to memory. A block goes down strips of the image as those of kernels/conv/strip.cuh
// do, two rows of the input per stage, its weights in registers.
//
// Each convolution has twelve tiles of eight outputs, for eight warps. Of the two that share a scheduler, one
// has two tiles of the 3 × 3 and one of the 1 × 1, the other one and two: every scheduler has as many
// products.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/strip.cuh"

namespace kirari::gpu::cuda::gmflow_backbone::down {

using resident::as_half2;
using resident::as_word;
using strip::Frag;
using strip::kThreads;

// --- Geometry ---

inline constexpr int kIn = 64, kOut = 96;                   // inputs, outputs of each convolution
inline constexpr int kFrags = 2, kSpan = 16 * kFrags;       // of a strip: pixels of the output
inline constexpr int kInner = kIn / 16, kPieces = kIn / 8;  // k steps; pieces of 16 bytes of a pixel
inline constexpr int kLine = kIn * 2, kColumns = 2 * kSpan + 1, kRow = kColumns * kLine, kSlot = 2 * kRow;

// Shared memory: the input of the convolutions, a stage that is multiplied and two on their way; what is
// added to them, for the two on their way alone; the table of the stages; the scales of what is added.
inline constexpr int kAhead = 2, kSlots = kAhead + 1;
using Way = strip::Descent<kSpan, 1, 0>;
inline constexpr int kAdded = kSlots * kSlot, kTable = kAdded + kAhead * kSlot;
inline constexpr int kScales = kTable + Way::kBytes, kShared = kScales + 2 * kLine;

// A piece of a pixel of a slot: the eight rows an ldmatrix reads, one column out of two, on distinct banks.
__host__ __device__ constexpr int place(int row, int column, int piece) {
  return row * kRow + column * kLine + ((piece ^ (column >> 1 & 7)) << 4);
}

// The tiles of a warp in a convolution, and its first output.
struct Tiles {
  int count, first;
  // The output of the column i of a tile: with two of them, the four values of a lane follow each other.
  __host__ __device__ constexpr int output(int tile, int i) const {
    return first + (count == 2 ? 4 * (i >> 1) + 2 * tile + (i & 1) : i);
  }
};
__host__ __device__ constexpr Tiles wide_tiles(int warp) {
  return warp < 4 ? Tiles{2, 16 * warp} : Tiles{1, 32 + 8 * warp};
}
__host__ __device__ constexpr Tiles narrow_tiles(int warp) {
  return warp < 4 ? Tiles{1, 8 * warp} : Tiles{2, 16 * warp - 32};
}

// --- Parameters ---

struct Output {
  __half* to = nullptr;  // NHWC, kOut channels
  const float* bias = nullptr;
  float* sums = nullptr;  // [block][Σx, Σx²][kOut]
};
struct Params {
  // The input, NHWC: skip + relu(gain · in + offset), where skip is a sum of rectified values.
  const char* skip = nullptr;
  const char* in = nullptr;
  const float2* in_stats = nullptr;  // mean, inverse deviation
  const char* outside = nullptr;     // stands for in around the image: sixteen bytes the Relu brings to zero
  const uint4* w = nullptr;          // pack
  int ih = 0, iw = 0, oh = 0, ow = 0;
  Output wide, narrow;  // of the 3 × 3, of the 1 × 1
};

// The words of the weights of a lane: for each row, column and k step of the 3 × 3, its tiles, then those of
// the 1 × 1.
constexpr int words(int warp) {
  return (9 * wide_tiles(warp).count + narrow_tiles(warp).count) * kInner * 2;
}
inline constexpr int kFours = words(0) / 4;
static_assert(words(0) % 4 == 0 && words(4) % 4 == 0 && words(4) < words(0));

// --- Block ---

struct Worker {
  const Params& p;
  const std::uint32_t base;
  const int tid, warp, lane;
  std::uint32_t wide[3][3][kInner][2][2], narrow[kInner][2][2];  // weights: [row][column][k step][tile]
  std::uint32_t bias[2][2];                                      // [convolution][tile]
  Frag late[kFrags][2];       // the sums the next stage will finish: [sixteen pixels][tile]
  float total[2][2][4] = {};  // [convolution][tile][Σx of two outputs, Σx² of the same]

  __device__ __forceinline__ Worker(const Params& params, unsigned char* shared, int thread)
      : p(params), base(ptx::smem_u32(shared)), tid(thread), warp(thread >> 5), lane(thread & 31) {}

  // --- Input: a thread has the same eight channels of every sixteenth pixel of a row ---
  __device__ __forceinline__ void scales(unsigned char* raw) const {
    if (tid >= kIn) return;
    const float2 of = __ldg(p.in_stats + tid);
    auto* const to = reinterpret_cast<__half*>(raw + kScales) + tid;
    to[0] = __float2half_rn(of.y);
    to[kIn] = __float2half_rn(-of.x * of.y);
  }
  __device__ __forceinline__ std::uint32_t mine(int slot) const {
    return base + static_cast<std::uint32_t>(slot * kSlot + place(tid >> 3 & 1, tid >> 4, tid & 7));
  }
  template <class Each>
  __device__ __forceinline__ void pieces(const Each& each) const {
#pragma unroll
    for (int i = 0; i < (kColumns + 15) / 16; ++i) {
      if (16 * i + (tid >> 4) >= kColumns) break;
      each(16 * i);
    }
  }
  __device__ __forceinline__ void call(int slot, int added, strip::Spot s) const {
    const int x = 2 * s.x - 1 + (tid >> 4), y = 2 * s.y + (tid >> 3 & 1);
    const long from = (static_cast<long>(y) * p.iw + x) * kLine + (tid & 7) * 16;
    const std::uint32_t to = mine(slot), extra = mine(added) + kAdded;
    const bool row = resident::within(y, p.ih);
    pieces([&](int column) {
      const bool ok = row && resident::within(x + column, p.iw);
      const auto far = static_cast<std::uint32_t>(column * kLine);
      ptx::cp_async16(to + far, p.skip + from + far, ok);
      ptx::cp_async16(extra + far, ok ? p.in + from + far : p.outside, true);
    });
    ptx::cp_async_commit();
  }
  // By the threads that have called them: no meeting point in between.
  __device__ __forceinline__ void add(int slot, int added) const {
    const std::uint32_t scale = base + kScales + static_cast<std::uint32_t>((tid & 7) * 16);
    const uint4 gain = ptx::lds128(scale), offset = ptx::lds128(scale + kLine);
    const std::uint32_t to = mine(slot), extra = mine(added) + kAdded;
    const __half2 zero = __float2half2_rn(0.F);
    const auto sum = [&](std::uint32_t x, std::uint32_t v, std::uint32_t g, std::uint32_t o) {
      return as_word(__hadd2(as_half2(x), __hmax2(__hfma2(as_half2(g), as_half2(v), as_half2(o)), zero)));
    };
    pieces([&](int column) {
      const auto far = static_cast<std::uint32_t>(column * kLine);
      const uint4 x = ptx::lds128(to + far), v = ptx::lds128(extra + far);
      ptx::sts128(to + far, make_uint4(sum(x.x, v.x, gain.x, offset.x), sum(x.y, v.y, gain.y, offset.y),
                                       sum(x.z, v.z, gain.z, offset.z), sum(x.w, v.w, gain.w, offset.w)));
    });
  }

  // --- Weights ---
  template <int Wide, int Narrow>
  __device__ __forceinline__ void weights() {
    uint4 four{};
    int n = 0;
    const auto word = [&](std::uint32_t& to) {
      if (n % 4 == 0) four = __ldg(p.w + n / 4 * kThreads + tid);
      to = n % 4 == 0 ? four.x : n % 4 == 1 ? four.y : n % 4 == 2 ? four.z : four.w;
      ++n;
    };
#pragma unroll
    for (int i = 0; i < 9 * kInner; ++i)
#pragma unroll
      for (int o = 0; o < 2 * Wide; ++o)
        word(wide[i / (3 * kInner)][i / kInner % 3][i % kInner][o / 2][o % 2]);
#pragma unroll
    for (int k = 0; k < kInner; ++k)
#pragma unroll
      for (int o = 0; o < 2 * Narrow; ++o) word(narrow[k][o / 2][o % 2]);
    const auto biases = [&](std::uint32_t (&to)[2], const Output& out, Tiles tiles) {
#pragma unroll
      for (int o = 0; o < 2; ++o) {
        const float* const from = out.bias + tiles.output(o % tiles.count, 2 * (lane & 3));
        to[o] = as_word(__floats2half2_rn(__ldg(from), __ldg(from + 1)));
      }
    };
    biases(bias[0], p.wide, wide_tiles(warp));
    biases(bias[1], p.narrow, narrow_tiles(warp));
#pragma unroll
    for (auto& f : late)
#pragma unroll
      for (Frag& v : f) v.clear();
  }

  // --- Products ---
  // Sixteen pixels of a row: the two rows of the input finish the sums of the 3 × 3, the second one begins
  // those of the next row; the 1 × 1 has the centre alone.
  template <int Wide, int Narrow>
  __device__ __forceinline__ void multiply(int slot, int f, strip::Spot s) {
    const std::uint32_t from = base + static_cast<std::uint32_t>(slot * kSlot);
    Frag next[2], one[2];
#pragma unroll
    for (int o = 0; o < 2; ++o) next[o].clear(), one[o].clear();
#pragma unroll
    for (int k = 0; k < kInner; ++k)
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          std::uint32_t a[4];
          const int column = 2 * (16 * f + (lane & 15)) + c;
          ptx::ldmatrix4(a, from + static_cast<std::uint32_t>(place(r, column, 2 * k + (lane >> 4))));
#pragma unroll
          for (int o = 0; o < Wide; ++o) {
            late[f][o].mma(a, wide[r + 1][c][k][o]);
            if (r == 1) next[o].mma(a, wide[0][c][k][o]);
          }
          if (r == 0 && c == 1)
#pragma unroll
            for (int o = 0; o < Narrow; ++o) one[o].mma(a, narrow[k][o]);
        }
    if (s.gives) {
      leave<Wide>(p.wide, wide_tiles(warp).first, late[f], bias[0], total[0], s.x + 16 * f, s.y);
      leave<Narrow>(p.narrow, narrow_tiles(warp).first, one, bias[1], total[1], s.x + 16 * f, s.y);
    }
#pragma unroll
    for (int o = 0; o < Wide; ++o) late[f][o] = next[o];
  }

  // --- Outputs ---
  template <int Count>
  __device__ __forceinline__ void leave(const Output& out, int first, const Frag (&sum)[2],
                                        const std::uint32_t (&offset)[2], float (&all)[2][4], int x,
                                        int y) const {
    const int channel = first + 2 * Count * (lane & 3);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int column = x + (lane >> 2) + 8 * h;
      if (column >= p.ow) break;
      __half2 v[2];
#pragma unroll
      for (int o = 0; o < Count; ++o) {
        v[o] = __hadd2(as_half2(sum[o].r[h]), as_half2(offset[o]));
        const float2 two = __half22float2(v[o]);
        all[o][0] += two.x;
        all[o][1] += two.y;
        all[o][2] = fmaf(two.x, two.x, all[o][2]);
        all[o][3] = fmaf(two.y, two.y, all[o][3]);
      }
      __half* const to = out.to + (static_cast<long>(y) * p.ow + column) * kOut + channel;
      if constexpr (Count == 2)
        *reinterpret_cast<uint2*>(to) = make_uint2(as_word(v[0]), as_word(v[1]));
      else
        *reinterpret_cast<std::uint32_t*>(to) = as_word(v[0]);
    }
  }
  // Once the last row has left: the eight lanes that have the same outputs, always in the same order.
  __device__ __forceinline__ void close(const Output& out, Tiles tiles, const float (&all)[2][4]) const {
#pragma unroll
    for (int o = 0; o < 2; ++o)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float v = all[o][i];
#pragma unroll
        for (int apart = 4; apart < 32; apart *= 2) v += __shfl_xor_sync(~0U, v, apart);
        if (lane < 4 && o < tiles.count)
          out.sums[(static_cast<long>(blockIdx.x) * 2 + i / 2) * kOut + tiles.output(o, 2 * lane + i % 2)] =
              v;
      }
  }
};

__global__ void __launch_bounds__(kThreads, 1) down_kernel(Params p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800  // sm_75 has neither cp.async nor the shared memory
  extern __shared__ __align__(128) unsigned char raw[];
  auto* const table = reinterpret_cast<std::uint32_t*>(raw + kTable);
  Worker me(p, raw, static_cast<int>(threadIdx.x));
  const int stages = Way::write(table, p.ow, 0, p.oh);
  me.scales(raw);
  __syncthreads();
#pragma unroll
  for (int i = 0; i < kAhead; ++i)
    if (i < stages) me.call(i, i, Way::at(table, i));
  const bool heavy = me.warp < 4;
  if (heavy)
    me.weights<2, 1>();
  else
    me.weights<1, 2>();
  if (stages > 1)
    ptx::cp_async_wait<kAhead - 1>();
  else
    ptx::cp_async_wait<0>();
  if (stages > 0) me.add(0, 0);
  __syncthreads();

  int slot = 0;
#pragma unroll 1
  for (int s = 0; s < stages; ++s) {
    const int next = slot == kSlots - 1 ? 0 : slot + 1;
    const bool more = s + kAhead < stages;
    // The slot multiplied in the stage before, and what was added to this one, take the rows two stages
    // ahead.
    if (more) me.call(slot == 0 ? kSlots - 1 : slot - 1, s & 1, Way::at(table, s + kAhead));
    const strip::Spot now = Way::at(table, s);
#pragma unroll
    for (int f = 0; f < kFrags; ++f)
      if (heavy)
        me.multiply<2, 1>(slot, f, now);
      else
        me.multiply<1, 2>(slot, f, now);
    if (more)
      ptx::cp_async_wait<kAhead - 1>();
    else
      ptx::cp_async_wait<0>();
    if (s + 1 < stages) me.add(next, (s + 1) & 1);
    __syncthreads();
    slot = next;
  }
  me.close(p.wide, wide_tiles(me.warp), me.total[0]);
  me.close(p.narrow, narrow_tiles(me.warp), me.total[1]);
#endif
}

}  // namespace kirari::gpu::cuda::gmflow_backbone::down
