// The end of DistilDRBA (end.h): the bilinear Resize of the graph, half-pixel, its borders repeated.
//
// Between the centres of two texels there are as many pixels as the scale: a thread makes two of them in a
// row, on four rows, all between the same four texels. The rows then follow by one addition per value.
#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/nets/drba/end.h"

namespace kirari::gpu::cuda::drba {
namespace {

constexpr int kTwos = 32, kFours = 8;  // of a block: pairs of columns, sets of rows

// The four values of a flow, then the mask.
struct Values {
  float v[5];
};
__device__ __forceinline__ Values blend(const Values& a, const Values& b, float t) {
  Values to;
#pragma unroll
  for (int i = 0; i < 5; ++i) to.v[i] = fmaf(t, b.v[i] - a.v[i], a.v[i]);
  return to;
}

__global__ void __launch_bounds__(kTwos* kFours) end(const EndParams p) {
  // The first texels are at −1: the border, which only has half of the pixels.
  const int two = 2 * static_cast<int>(blockIdx.x * kTwos + threadIdx.x),
            four = 4 * static_cast<int>(blockIdx.y * kFours + threadIdx.y);
  const int left = two / p.scale - 1, top = four / p.scale - 1;
  const int width = p.flow.width * p.scale, height = p.flow.height * p.scale;
  const int x = two - p.scale / 2, y = four - p.scale / 2;
  if (x < 0 || x >= width) return;

  const auto clamped = [](int v, int count) { return min(max(v, 0), count - 1); };
  const auto texel = [&](int row, int column) {
    const int at = clamped(row, p.flow.height) * p.flow.width + clamped(column, p.flow.width);
    const uint2 flow = __ldg(static_cast<const uint2*>(p.flow.data) + at);
    const float2 first = ptx::unpack_half2(flow.x), second = ptx::unpack_half2(flow.y);
    const auto s = static_cast<float>(p.scale);
    return Values{{s * first.x, s * first.y, s * second.x, s * second.y,
                   __half2float(__ldg(static_cast<const __half*>(p.mask) + at))}};
  };
  const float step = 1.F / static_cast<float>(p.scale);
  const Values above[2] = {texel(top, left), texel(top, left + 1)},
               below[2] = {texel(top + 1, left), texel(top + 1, left + 1)};
  Values now[2], next[2];  // of a pixel: on the row, from a row to the next
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const float across = (static_cast<float>(two % p.scale + i) + .5F) * step,
                down = (static_cast<float>(four % p.scale) + .5F) * step;
    const Values up = blend(above[0], above[1], across), low = blend(below[0], below[1], across);
    now[i] = blend(up, low, down);
#pragma unroll
    for (int k = 0; k < 5; ++k) next[i].v[k] = (low.v[k] - up.v[k]) * step;
  }
#pragma unroll
  for (int row = 0; row < 4; ++row) {
    if (y + row >= 0 && y + row < height) {
      const int at = ((y + row) * width + x) / 2;
      const auto flow = [&](int i, int k) { return ptx::half2_bits(now[i].v[2 * k], now[i].v[2 * k + 1]); };
      const auto mask = [&](int i) {
        constexpr float kLog2E = 1.442695041F;
        return ptx::inverse_fast(1.F + ptx::exp2_fast(-kLog2E * now[i].v[4]));
      };
      static_cast<uint4*>(p.motion.flow)[at] = make_uint4(flow(0, 0), flow(0, 1), flow(1, 0), flow(1, 1));
      static_cast<std::uint32_t*>(p.motion.mask)[at] = ptx::half2_bits(mask(0), mask(1));
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int k = 0; k < 5; ++k) now[i].v[k] += next[i].v[k];
  }
}

}  // namespace

cudaError_t launch_end(const EndParams& params, cudaStream_t stream) {
  const auto blocks = [](int count, int size) { return static_cast<unsigned>((count + size - 1) / size); };
  const int s = params.scale;
  end<<<dim3(blocks((params.flow.width + 1) * s / 2, kTwos),
             blocks((params.flow.height + 1) * s / 4, kFours)),
        dim3(kTwos, kFours), 0, stream>>>(params);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda::drba
