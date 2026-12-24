// The 7 × 7 of stride 2 that opens GMFlow's backbone, from the three planes of an image to 64 outputs, with
// the weights in the registers of one block per SM (docs/cuda-kernels.md). The block goes down strips of the
// image as those of kernels/conv/strip.cuh do, two rows of the input per stage, and keeps in registers the
// sums that the next rows will finish.
//
// A row of the kernel and the pixel on its left, whose weight is zero, read eight values of a plane, from the
// column 2x − 4: the sixteen bytes that a row of an ldmatrix takes, were they aligned. They are copied apart
// for each x, and normalized on the way. The two rows of a stage make three steps of sixteen inputs, that all
// the sums under way read: eleven products per tile of outputs, against 9.2 without the zeros.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/strip.cuh"

namespace kirari::gpu::cuda::gmflow_backbone::stem {

using resident::as_half2;
using resident::as_word;
using strip::Frag;
using strip::kThreads;

// --- Geometry ---

inline constexpr int kOut = 64, kPlanes = 3, kTaps = 7;
inline constexpr int kParts = 2,
                     kTiles = kOut / 8 / kParts;       // the outputs are shared by two halves of the warps
inline constexpr int kGroup = 4, kSpan = 16 * kGroup;  // a half goes over the pixels of a strip
inline constexpr int kUnder = 3;                       // rows of the output under way between two stages
inline constexpr int kLines = 2 * kPlanes, kSteps = kLines / 2;
using Way = strip::Descent<kSpan, kUnder, 0>;

// Shared memory: the values of each x, line after line, for the stage that is multiplied and the next one;
// the lines as they are in the image, from the column 2x − 8 of the strip; the table of the stages.
inline constexpr int kPiece = 16, kLine = kSpan * kPiece, kSlot = kLines * kLine;
inline constexpr int kAhead = 3, kRawPieces = kSpan / 4 + 2, kRawLine = kRawPieces * kPiece;
inline constexpr int kRaw = 2 * kSlot, kTable = kRaw + kAhead * kLines * kRawLine;
inline constexpr int kShared = kTable + Way::kBytes;

// A line of a stage: a row (the first, 2y + 2, or the second) of a plane. The products take them by two; the
// third plane is in the middle, so that the row that opens with the second one alone skips a step.
struct Line {
  int row, plane;
};
__host__ __device__ constexpr Line line(int i) {
  return i < kPlanes ? Line{0, i} : Line{1, (i + 2) % kPlanes};
}
// The row of the kernel that the row r of a stage meets for the output it finishes later by `after` stages;
// −1 if none.
__host__ __device__ constexpr int tap(int after, int r) {
  return 5 - 2 * after + r;
}
__host__ __device__ constexpr bool skipped(int after, int step) {
  return after == kUnder && step == 0;
}
// The output of the column i of a tile: the four values of a lane follow each other in two tiles.
__host__ __device__ constexpr int output(int part, int tile, int i) {
  return kOut / kParts * part + 16 * (tile >> 1) + 4 * (i >> 1) + 2 * (tile & 1) + (i & 1);
}

struct Params {
  const __half* in = nullptr;       // the three planes, their rows a multiple of eight long
  const __half* outside = nullptr;  // [plane][8]: stands for the image around it
  float shift[kPlanes] = {}, gain[kPlanes] = {};
  int ih = 0, iw = 0, oh = 0, ow = 0;
  const uint4* w = nullptr;  // pack
  const float* bias = nullptr;
  __half* out = nullptr;  // NHWC, kOut channels
  float* sums = nullptr;  // [block][Σx, Σx²][kOut]
};
inline constexpr int kWords = ((kUnder + 1) * kSteps - 1) * kTiles * 2;  // of the weights of a lane
static_assert(kWords % 4 == 0);

// --- Block ---

struct Worker {
  const Params& p;
  unsigned char* const shared;
  const std::uint32_t base;
  const int tid, warp, lane;
  std::uint32_t w[kUnder + 1][kSteps][kTiles][2];  // [stages before its end][step][tile]
  std::uint32_t bias[kTiles];
  Frag late[kUnder][kTiles];
  float total[kTiles][4] = {};  // Σx of two outputs, Σx² of the same

  __device__ __forceinline__ Worker(const Params& params, unsigned char* raw, int thread)
      : p(params), shared(raw), base(ptx::smem_u32(raw)), tid(thread), warp(thread >> 5), lane(thread & 31) {}

  // A warp calls a line of the image.
  __device__ __forceinline__ void call(int raw, strip::Spot s) const {
    if (warp < kLines && lane < kRawPieces) {
      const Line of = line(warp);
      const int y = 2 * s.y + 2 + of.row, x = 2 * s.x + 8 * (lane - 1);
      const bool ok = resident::within(y, p.ih) && resident::within(x, p.iw);
      const __half* const from = p.in + (static_cast<long>(of.plane) * p.ih + y) * p.iw + x;
      ptx::cp_async16(
          base + static_cast<std::uint32_t>(kRaw + (raw * kLines + warp) * kRawLine + lane * kPiece),
          ok ? from : p.outside + 8 * of.plane, true);
    }
    ptx::cp_async_commit();
  }
  // Without an index into the parameters, which would put them on the stack.
  __device__ __forceinline__ static __half2 of(const float (&planes)[kPlanes], int plane) {
    return __float2half2_rn(plane == 0 ? planes[0] : plane == 1 ? planes[1] : planes[2]);
  }
  // The eight values of each x, from the lines that have come.
  __device__ __forceinline__ void spread(int raw, int slot) const {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int rank = tid + i * kThreads;
      if (rank >= kLines * kSpan) break;
      const int x = rank % kSpan, l = rank / kSpan;
      const auto* const from =
          reinterpret_cast<const std::uint32_t*>(shared + kRaw + (raw * kLines + l) * kRawLine) + x + 2;
      const __half2 shift = of(p.shift, line(l).plane), gain = of(p.gain, line(l).plane);
      std::uint32_t v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) v[j] = as_word(__hmul2(__hsub2(as_half2(from[j]), shift), gain));
      ptx::sts128(base + static_cast<std::uint32_t>(slot * kSlot + l * kLine + x * kPiece),
                  make_uint4(v[0], v[1], v[2], v[3]));
    }
  }

  __device__ __forceinline__ void weights() {
    uint4 four{};
    int n = 0;
#pragma unroll
    for (int after = 0; after <= kUnder; ++after)
#pragma unroll
      for (int a = 0; a < kSteps; ++a) {
        if (skipped(after, a)) continue;
#pragma unroll
        for (int i = 0; i < 2 * kTiles; ++i) {
          if (n % 4 == 0) four = __ldg(p.w + n / 4 * kThreads + tid);
          w[after][a][i / 2][i % 2] = n % 4 == 0   ? four.x
                                      : n % 4 == 1 ? four.y
                                      : n % 4 == 2 ? four.z
                                                   : four.w;
          ++n;
        }
      }
#pragma unroll
    for (int o = 0; o < kTiles; ++o) {
      const float* const from = p.bias + output(warp / kGroup, o, 2 * (lane & 3));
      bias[o] = as_word(__floats2half2_rn(__ldg(from), __ldg(from + 1)));
#pragma unroll
      for (auto& row : late) row[o].clear();
    }
  }

  __device__ __forceinline__ void multiply(int slot, strip::Spot s) {
    std::uint32_t a[kSteps][4];
    const int x = 16 * (warp % kGroup) + (lane & 15);
#pragma unroll
    for (int i = 0; i < kSteps; ++i)
      ptx::ldmatrix4(
          a[i], base + static_cast<std::uint32_t>(slot * kSlot + (2 * i + (lane >> 4)) * kLine + x * kPiece));
    Frag sum[kUnder + 1][kTiles];
#pragma unroll
    for (int o = 0; o < kTiles; ++o) {
#pragma unroll
      for (int after = 0; after < kUnder; ++after) sum[after][o] = late[after][o];
      sum[kUnder][o].clear();
    }
#pragma unroll
    for (int i = 0; i < kSteps; ++i)
#pragma unroll
      for (int after = 0; after <= kUnder; ++after) {
        if (skipped(after, i)) continue;
#pragma unroll
        for (int o = 0; o < kTiles; ++o) sum[after][o].mma(a[i], w[after][i][o]);
      }
    if (s.gives) leave(sum[0], s.x + 16 * (warp % kGroup), s.y);
#pragma unroll
    for (int after = 0; after < kUnder; ++after)
#pragma unroll
      for (int o = 0; o < kTiles; ++o) late[after][o] = sum[after + 1][o];
  }

  __device__ __forceinline__ void leave(const Frag (&sum)[kTiles], int x, int y) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int column = x + (lane >> 2) + 8 * h;
      if (column >= p.ow) break;
      __half* const to = p.out + (static_cast<long>(y) * p.ow + column) * kOut;
#pragma unroll
      for (int o = 0; o < kTiles; o += 2) {
        std::uint32_t v[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const __half2 pair = __hadd2(as_half2(sum[o + i].r[h]), as_half2(bias[o + i]));
          const float2 two = __half22float2(pair);
          float (&all)[4] = total[o + i];
          all[0] += two.x;
          all[1] += two.y;
          all[2] = fmaf(two.x, two.x, all[2]);
          all[3] = fmaf(two.y, two.y, all[3]);
          v[i] = as_word(pair);
        }
        *reinterpret_cast<uint2*>(to + output(warp / kGroup, o, 2 * (lane & 3))) = make_uint2(v[0], v[1]);
      }
    }
  }
  // Once the last row has left: the eight lanes, then the four warps that have the same outputs, always in
  // the same order.
  __device__ __forceinline__ void close() const {
    auto* const left = reinterpret_cast<float4*>(shared);
#pragma unroll
    for (int o = 0; o < kTiles; ++o) {
      float v[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = total[o][i];
#pragma unroll
        for (int apart = 4; apart < 32; apart *= 2) v[i] += __shfl_xor_sync(~0U, v[i], apart);
      }
      if (lane < 4) left[(warp * kTiles + o) * 4 + lane] = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    if (tid >= kOut / 2) return;
    // Of the pair `tid` of outputs: its part, its tile, its lane.
    const int part = tid / (kOut / 2 / kParts), o = tid / 4 % kTiles, l = tid % 4;
    float4 all = left[(part * kGroup * kTiles + o) * 4 + l];
#pragma unroll
    for (int g = 1; g < kGroup; ++g) {
      const float4 more = left[((part * kGroup + g) * kTiles + o) * 4 + l];
      all.x += more.x, all.y += more.y, all.z += more.z, all.w += more.w;
    }
    float* const to = p.sums + static_cast<long>(blockIdx.x) * 2 * kOut + output(part, o, 2 * l);
    *reinterpret_cast<float2*>(to) = make_float2(all.x, all.y);
    *reinterpret_cast<float2*>(to + kOut) = make_float2(all.z, all.w);
  }
};

__global__ void __launch_bounds__(kThreads, 1) stem_kernel(Params p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800  // sm_75 has no cp.async
  extern __shared__ __align__(128) unsigned char raw[];
  auto* const table = reinterpret_cast<std::uint32_t*>(raw + kTable);
  Worker me(p, raw, static_cast<int>(threadIdx.x));
  const int stages = Way::write(table, p.ow, 0, p.oh);
  __syncthreads();
  if (stages > 0) me.call(0, Way::at(table, 0));
  if (stages > 1) me.call(1, Way::at(table, 1));
  me.weights();
  ptx::cp_async_wait<0>();
  __syncthreads();
  if (stages > 0) me.spread(0, 0);
  if (stages > 2) me.call(2, Way::at(table, 2));
  __syncthreads();

  // The lines of the stage s are at s mod 3; those of the next one, that have come, are spread in the place
  // of those multiplied before.
  int raw_of = 0;
#pragma unroll 1
  for (int s = 0; s < stages; ++s) {
    const int next = raw_of == kAhead - 1 ? 0 : raw_of + 1;
    if (s + kAhead < stages) me.call(raw_of, Way::at(table, s + kAhead));
    if (s + 1 < stages) me.spread(next, ~s & 1);
    me.multiply(s & 1, Way::at(table, s));
    if (s + kAhead < stages)
      ptx::cp_async_wait<1>();
    else
      ptx::cp_async_wait<0>();
    __syncthreads();
    raw_of = next;
  }
  me.close();
#endif
}

}  // namespace kirari::gpu::cuda::gmflow_backbone::stem
