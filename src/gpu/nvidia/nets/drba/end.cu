// The end of DistilDRBA (end.h): the bilinear Resize of the graph, half-pixel, its borders repeated.
//
// Four pixels in a row lie between the centres of two texels: a thread makes two of them, on four rows, all
// between the same four texels. The rows then follow by one addition per value. A block is one warp.
#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/resident.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/nets/drba/end.h"
#include "kernels/spec/drba_fused.h"

namespace kirari::gpu::cuda::drba {
namespace {

constexpr int kScale = kernels::kDrbaFusedReduce;
constexpr float kStep = 1.F / kScale;
constexpr int kTwos = 128;  // of a block: pairs of columns (4 warps/block)

// The four values of a flow, in pixels of the image, then the mask.
struct Values {
  float v[5];
};
__device__ __forceinline__ Values blend(const Values& a, const Values& b, float t) {
  Values to;
#pragma unroll
  for (int i = 0; i < 5; ++i) to.v[i] = fmaf(t, b.v[i] - a.v[i], a.v[i]);
  return to;
}
__device__ __forceinline__ std::uint32_t packed(float lo, float hi) {
  return resident::as_word(__floats2half2_rn(lo, hi));
}

__global__ void __launch_bounds__(kTwos) end(const EndParams p) {
  // The first texels are at −1: the border, which only has half of the pixels.
  const int two = static_cast<int>(blockIdx.x * kTwos + threadIdx.x);
  const int left = two / 2 - 1, top = static_cast<int>(blockIdx.y) - 1;
  const int width = p.flow.width * kScale, height = p.flow.height * kScale;
  const int x = 2 * two - kScale / 2, y = kScale * top + kScale / 2;
  if (x < 0 || x >= width) return;

  const auto clamped = [](int v, int count) { return min(max(v, 0), count - 1); };
  const auto texel = [&](int row, int column) {
    const int at = clamped(row, p.flow.height) * p.flow.width + clamped(column, p.flow.width);
    const uint2 flow = __ldg(static_cast<const uint2*>(p.flow.data) + at);
    const float2 first = ptx::unpack_half2(flow.x), second = ptx::unpack_half2(flow.y);
    // Clamped here, once for the eight pixels: what lies between two finite values is finite too.
    const auto scaled = [](float v) {
      constexpr float kLargest = 65504.F / kScale;
      return kScale * fminf(fmaxf(v, -kLargest), kLargest);
    };
    return Values{{scaled(first.x), scaled(first.y), scaled(second.x), scaled(second.y),
                   __half2float(__ldg(static_cast<const __half*>(p.mask) + at))}};
  };
  const Values above[2] = {texel(top, left), texel(top, left + 1)},
               below[2] = {texel(top + 1, left), texel(top + 1, left + 1)};
  Values now[2], next[2];  // of a pixel: on the row, from a row to the next
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float across = (static_cast<float>(two % 2 * 2 + i) + .5F) * kStep;
    const Values up = blend(above[0], above[1], across), low = blend(below[0], below[1], across);
    now[i] = blend(up, low, .5F * kStep);
#pragma unroll
    for (int k = 0; k < 5; ++k) next[i].v[k] = (low.v[k] - up.v[k]) * kStep;
  }
#pragma unroll
  for (int row = 0; row < kScale; ++row) {
    if (y + row >= 0 && y + row < height) {
      const int at = ((y + row) * width + x) / 2;
      const auto flow = [&](int i, int k) { return packed(now[i].v[2 * k], now[i].v[2 * k + 1]); };
      const auto mask = [&](int i) {
        constexpr float kLog2E = 1.442695041F;
        return ptx::inverse_fast(1.F + ptx::exp2_fast(-kLog2E * now[i].v[4]));
      };
      static_cast<uint4*>(p.motion.flow)[at] = make_uint4(flow(0, 0), flow(0, 1), flow(1, 0), flow(1, 1));
      static_cast<std::uint32_t*>(p.motion.mask)[at] = packed(mask(0), mask(1));
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int k = 0; k < 5; ++k) now[i].v[k] += next[i].v[k];
  }
}

}  // namespace

cudaError_t launch_end(const EndParams& params, cudaStream_t stream) {
  const unsigned across = static_cast<unsigned>(2 * (params.flow.width + 1) + kTwos - 1) / kTwos;
  end<<<dim3(across, static_cast<unsigned>(params.flow.height + 1)), kTwos, 0, stream>>>(params);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda::drba
