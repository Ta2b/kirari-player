// A 3×3 layer by the resident Winograd (kernels/conv/winograd.cuh), C of its inputs to C of its outputs per
// block: a wider layer takes its inputs one piece after the other, each launch adding to what the one before
// has left in the output, and its pieces of outputs side by side in the same launch (blockIdx.y). The PReLU
// of the input, the residual and the PReLU of the output are in the kernel.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/winograd.cuh"

namespace kirari::gpu::cuda::winograd {

using resident::Stride;

struct LayerParams : Params {
  const char* more = nullptr;  // added before the activation: a residual, or out itself after other inputs
  char* out = nullptr;         // may be more: a tile reads its own pixels before it writes them
  Ring more_ring, out_ring;
  Stride in_at, out_at;             // out_at: of more too
  __half2 in_slope{}, out_slope{};  // the slope in both halves: no register to hold it
  int split = 0;                    // Two: the row where the second image starts, a multiple of the tiles'
};

// Two: two images one above the other, each with its zeros around it.
template <int C, bool In, bool More, bool Out, bool Two = false>
struct Layer : Worker<C, Layer<C, In, More, Out, Two>, LayerParams> {
  using Base = Worker<C, Layer<C, In, More, Out, Two>, LayerParams>;
  using S = Shape<C>;
  using Base::p;
  using Base::raw;
  using Base::self;
  using Base::tid;
  static constexpr bool kFree = true, kCloses = false;
  static constexpr int kSums = 1;

  __device__ __forceinline__ Layer(const LayerParams& params, unsigned char* shared, int thread)
      : Base(params, shared, thread) {}

  // blockIdx.y: the piece of C outputs, whose weights and biases follow those of the piece before.
  __device__ __forceinline__ const uint4* taps() const {
    return p.w + blockIdx.y * static_cast<unsigned>(S::kTapWords / 4 * S::kOut * 32);
  }
  __device__ __forceinline__ float ask_constants() const {
    return tid < C ? __ldg(p.bias + blockIdx.y * static_cast<unsigned>(C) + tid) : 0.F;
  }
  __device__ __forceinline__ void put_constants(float read) const {
    if (tid < C) *reinterpret_cast<__half*>(raw + S::kBias + 2 * tid) = __float2half_rn(read);
  }
  __device__ __forceinline__ const char* source(int x, int y, int piece) const {
    return p.in + static_cast<unsigned long>(p.in_ring.at(y)) * static_cast<unsigned>(p.in_at.row) +
           static_cast<unsigned>(x * p.in_at.pixel + piece * p.in_at.piece);
  }
  __device__ __forceinline__ bool row_there(int y, int top) const {
    if constexpr (Two) return resident::within(top < p.split ? y : y - p.split, p.split);
    return Base::row_there(y, top);
  }
  __device__ __forceinline__ bool rows_around(int top) const {
    if constexpr (Two) {
      const int row = top < p.split ? top : top - p.split;
      return row > 0 && row + kHeight < p.split;
    }
    return Base::rows_around(top);
  }
  __device__ __forceinline__ Four entered(Four v) const {
    if constexpr (In) return resident::rectified(v, p.in_slope);
    return v;
  }
  __device__ __forceinline__ void leave(std::uint32_t m, int2 at) const {
    const Self me = self();
    const int u = me.lane & 15;
    if (C != 64 && u >= C / 4) return;
    const int x = at.x + 4 * me.warp + 2 * (me.lane >> 4);
    const bool whole = at.y >= p.y0 && at.y + kHeight <= p.y1 && at.x + kWidth <= p.fw;
    const auto eight =
        static_cast<unsigned>((blockIdx.y * (C / 8) + (u >> 1)) * p.out_at.piece + (u & 1) * 8);
    const auto place = [&](Ring ring, int y) {
      return static_cast<unsigned long>(ring.at(y)) * static_cast<unsigned>(p.out_at.row) + eight;
    };
    // They come while the outputs are put together. Outside the rows to write, any pixel will do.
    uint2 more[kCellH * kCellW];
    if constexpr (More)
#pragma unroll
      for (int k = 0; k < kCellH; ++k) {
        const int y = whole ? at.y + k : min(max(at.y + k, p.y0), p.y1 - 1);
        const char* const from = p.more + place(p.more_ring, y);
#pragma unroll
        for (int c = 0; c < kCellW; ++c)
          more[2 * k + c] = __ldg(reinterpret_cast<const uint2*>(
              from + static_cast<unsigned>((whole ? x + c : min(x + c, p.fw - 1)) * p.out_at.pixel)));
      }
    Four o[kCellH * kCellW];
    this->turn_back(o, m, me);
#pragma unroll
    for (int i = 0; i < kCellH * kCellW; ++i) {
      if constexpr (More) o[i] = o[i] + Four{as_half2(more[i].x), as_half2(more[i].y)};
      if constexpr (Out) o[i] = resident::rectified(o[i], p.out_slope);
    }
    const auto store = [&](bool all) {
#pragma unroll
      for (int k = 0; k < kCellH; ++k) {
        char* const to = p.out + place(p.out_ring, at.y + k) + static_cast<unsigned>(x * p.out_at.pixel);
        const bool written = all || (at.y + k >= p.y0 && at.y + k < p.y1);
#pragma unroll
        for (int c = 0; c < kCellW; ++c)
          if (written && (all || x + c < p.fw))
            *reinterpret_cast<uint2*>(to + static_cast<unsigned>(c * p.out_at.pixel)) =
                make_uint2(as_word(o[2 * k + c].a), as_word(o[2 * k + c].b));
      }
    };
    if (whole)
      store(true);
    else
      store(false);
  }
};

template <int C, bool In, bool More, bool Out, bool Two = false>
__global__ void __launch_bounds__(kThreads, 1) layer(const LayerParams p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800  // sm_75 has neither cp.async nor the shared memory
  extern __shared__ __align__(128) unsigned char raw[];
  Layer<C, In, More, Out, Two> block(p, raw, static_cast<int>(threadIdx.x));
  run<1113, 3334>(block);
#endif
}

using LayerKernel = void (*)(LayerParams);
template <int C>
LayerKernel layer_kernel(bool in, bool more, bool out) {
  static constexpr LayerKernel kernels[2][2][2]{
      {{layer<C, false, false, false>, layer<C, false, false, true>},
       {layer<C, false, true, false>, layer<C, false, true, true>}},
      {{layer<C, true, false, false>, layer<C, true, false, true>},
       {layer<C, true, true, false>, layer<C, true, true, true>}}};
  return kernels[in][more][out];
}

// The same for two images; none with a slope on the input.
template <int C>
LayerKernel layer_kernel_of_two(bool more, bool out) {
  static constexpr LayerKernel kernels[2][2]{
      {layer<C, false, false, false, true>, layer<C, false, false, true, true>},
      {layer<C, false, true, false, true>, layer<C, false, true, true, true>}};
  return kernels[more][out];
}

}  // namespace kirari::gpu::cuda::winograd
