// A 3×3 of GMFlow's CNN backbone by the resident Winograd (kernels/conv/winograd.cuh), C of its inputs to C
// of its outputs per block; a wider layer takes its inputs one piece after the other, as
// kernels/conv/winograd_layer.cuh does. Two things are its own, for the InstanceNorms of the backbone
// (nets/gmflow/backbone.cuh): the input is normalized and rectified as it enters, and the block adds up what
// it writes, Σx and Σx² per channel. The tiles of a block being always the same, so are the roundings.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/winograd.cuh"

namespace kirari::gpu::cuda::gmflow_backbone {

struct WinogradParams : winograd::Params {
  char* out = nullptr;
  int in_pixel = 0, out_pixel = 0;  // bytes, the rows without gaps
  // Of eight channels, less one: a power of two. The inputs beyond, whose weights are zero, read the first
  // ones again.
  int last_piece = 0;
  const float2* in_stats = nullptr;  // of the inputs: mean, inverse deviation
  const char* outside = nullptr;     // if they are normalized: sixteen bytes that the Relu brings to zero
  float* sums = nullptr;             // [block][Σx, Σx²][outputs of the layer]
};

// Norm: the input is normalized then rectified. More: added to what the launch before has left in out. Sums:
// of what is written, for the InstanceNorm that follows.
template <int C, bool Norm, bool More, bool Sums>
struct WinogradLayer : winograd::Worker<C, WinogradLayer<C, Norm, More, Sums>, WinogradParams> {
  using Base = winograd::Worker<C, WinogradLayer<C, Norm, More, Sums>, WinogradParams>;
  using S = winograd::Shape<C>;
  using Four = resident::Four;
  using Base::p;
  using Base::raw;
  using Base::self;
  using Base::tid;
  static constexpr bool kFree = true, kCloses = false;
  static constexpr int kSums = 1;
  // Four gains then four offsets, for the inputs of a lane.
  static constexpr int kCoefficients = S::kBias + S::kLine, kShared = kCoefficients + 2 * S::kLine;
  static constexpr unsigned kLanes = C == 64 ? 0xffffffffU : 0x0fff0fffU;  // those that have pixels

  // Of the four channels of the lane, over the two cells of its warp: Σx in its first half, Σx² in the other.
  float total[4] = {0.F, 0.F, 0.F, 0.F};

  __device__ __forceinline__ WinogradLayer(const WinogradParams& params, unsigned char* shared, int thread)
      : Base(params, shared, thread) {}

  struct Constants {
    float bias;
    float2 stats;
  };
  // blockIdx.y: the piece of C outputs, whose weights and biases follow those of the piece before.
  __device__ __forceinline__ const uint4* taps() const {
    return p.w + blockIdx.y * static_cast<unsigned>(S::kTapWords / 4 * S::kOut * 32);
  }
  __device__ __forceinline__ Constants ask_constants() const {
    const float2 none = make_float2(0.F, 0.F);
    if (tid >= C) return {0.F, none};
    return {__ldg(p.bias + blockIdx.y * static_cast<unsigned>(C) + tid),
            Norm ? __ldg(p.in_stats + ((tid >> 3 & p.last_piece) * 8 + (tid & 7))) : none};
  }
  __device__ __forceinline__ void put_constants(const Constants& read) const {
    if (tid >= C) return;
    *reinterpret_cast<__half*>(raw + S::kBias + 2 * tid) = __float2half_rn(read.bias);
    if constexpr (Norm) {
      auto* const to = reinterpret_cast<__half*>(raw + kCoefficients + (tid >> 2) * 16) + (tid & 3);
      to[0] = __float2half_rn(read.stats.y);
      to[4] = __float2half_rn(-read.stats.x * read.stats.y);
    }
  }
  __device__ __forceinline__ const char* source(int x, int y, int piece) const {
    return p.in + (static_cast<long>(y) * p.fw + x) * p.in_pixel + (piece & p.last_piece) * 16;
  }
  // The zeros around the image are those of the rectified input.
  __device__ __forceinline__ const char* outside() const
    requires Norm
  {
    return p.outside;
  }
  __device__ __forceinline__ Four entered(Four v) const {
    if constexpr (!Norm) return v;
    const uint4 k = *reinterpret_cast<const uint4*>(raw + kCoefficients + (tid & 15) * 16);
    const __half2 zero = __float2half2_rn(0.F);
    return {__hmax2(__hfma2(resident::as_half2(k.x), v.a, resident::as_half2(k.z)), zero),
            __hmax2(__hfma2(resident::as_half2(k.y), v.b, resident::as_half2(k.w)), zero)};
  }
  __device__ __forceinline__ void leave(std::uint32_t m, int2 at) {
    const winograd::Self me = self();
    const int u = me.lane & 15;
    if (C != 64 && u >= C / 4) return;
    const int x = at.x + 4 * me.warp + 2 * (me.lane >> 4);
    const auto eight = static_cast<int>((blockIdx.y * (C / 4) + u) * 8);
    const auto place = [&](int row, int column) {
      return reinterpret_cast<uint2*>(
          p.out + (static_cast<long>(at.y + row) * p.fw + x + column) * p.out_pixel + eight);
    };
    const bool whole = at.y + winograd::kHeight <= p.fh && at.x + winograd::kWidth <= p.fw;
    constexpr int kPixels = winograd::kCellH * winograd::kCellW;
    // They come while the outputs are put together. Outside the image, any pixel will do.
    uint2 more[kPixels];
    if constexpr (More)
#pragma unroll
      for (int i = 0; i < kPixels; ++i)
        more[i] = __ldg(
            place(whole ? i / 2 : min(i / 2, p.fh - 1 - at.y), whole ? i % 2 : min(i % 2, p.fw - 1 - x)));
    Four o[kPixels];
    this->turn_back(o, m, me);
    float s[4] = {0.F, 0.F, 0.F, 0.F}, s2[4] = {0.F, 0.F, 0.F, 0.F};
#pragma unroll
    for (int i = 0; i < kPixels; ++i) {
      if constexpr (More) o[i] = o[i] + Four{resident::as_half2(more[i].x), resident::as_half2(more[i].y)};
      if (!whole && (at.y + i / 2 >= p.fh || x + i % 2 >= p.fw)) continue;
      *place(i / 2, i % 2) = make_uint2(resident::as_word(o[i].a), resident::as_word(o[i].b));
      if constexpr (Sums) {
        const float2 a = __half22float2(o[i].a), b = __half22float2(o[i].b);
        const float v[4] = {a.x, a.y, b.x, b.y};
#pragma unroll
        for (int j = 0; j < 4; ++j) s[j] += v[j], s2[j] = fmaf(v[j], v[j], s2[j]);
      }
    }
    if constexpr (Sums)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        // Each half of the warp gives the other the sum that is not its own.
        const float mine = me.lane < 16 ? s[j] : s2[j], given = me.lane < 16 ? s2[j] : s[j];
        total[j] += mine + __shfl_xor_sync(kLanes, given, 16);
      }
  }
  // The sums of the eight warps, once the last tile has left.
  __device__ __forceinline__ void close_sums() const {
    if constexpr (!Sums) return;
    auto* const shared = reinterpret_cast<float4*>(raw);
    shared[tid] = make_float4(total[0], total[1], total[2], total[3]);
    __syncthreads();
    const int u = tid & 15;
    if (tid >= 32 || u >= C / 4) return;
    float4 all = shared[tid];
#pragma unroll
    for (int warp = 1; warp < winograd::kWarps; ++warp) {
      const float4 more = shared[tid + 32 * warp];
      all.x += more.x, all.y += more.y, all.z += more.z, all.w += more.w;
    }
    const int outputs = p.out_pixel / 2;
    float* const to = p.sums + (static_cast<long>(blockIdx.x) * 2 + (tid >> 4)) * outputs + blockIdx.y * C;
    *reinterpret_cast<float4*>(to + 4 * u) = all;
  }
};

template <int C, bool Norm, bool More, bool Sums>
__global__ void __launch_bounds__(winograd::kThreads, 1) winograd_kernel(const WinogradParams p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800  // sm_75 has neither cp.async nor the shared memory
  extern __shared__ __align__(128) unsigned char raw[];
  WinogradLayer<C, Norm, More, Sums> block(p, raw, static_cast<int>(threadIdx.x));
  winograd::run<1113, 3334>(block);
  block.close_sums();
#endif
}

}  // namespace kirari::gpu::cuda::gmflow_backbone
