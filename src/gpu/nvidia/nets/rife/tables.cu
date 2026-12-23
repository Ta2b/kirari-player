// The output of a block of RIFE put in the tables (tables.h): a thread per pixel of y, which writes its four
// texels, two by row.
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/nets/rife/tables.h"

namespace kirari::gpu::cuda::rife {
namespace {

constexpr int kThreads = 256;

// Two flows of two halves, added.
__device__ __forceinline__ std::uint32_t sum(std::uint32_t a, std::uint32_t b) {
  const float2 x = ptx::unpack_half2(a), y = ptx::unpack_half2(b);
  return ptx::half2_bits(x.x + y.x, x.y + y.y);
}

// The low halves of two words, or the high ones: the column 0 or 1 of two channels.
__device__ __forceinline__ std::uint32_t column(std::uint32_t a, std::uint32_t b, int x) {
  return x == 0 ? (a & 0xffffU) | b << 16U : a >> 16U | (b & 0xffff0000U);
}

__global__ void __launch_bounds__(kThreads) tables(const TablesParams p) {
  constexpr int kWords = kStoredChannels / 2;
  const int i = static_cast<int>(blockIdx.x * kThreads + threadIdx.x);
  if (i >= p.height * p.width) return;
  std::uint32_t v[kWords];
#pragma unroll
  for (int k = 0; k < kWords / 4; ++k) {
    const uint4 w = __ldg(static_cast<const uint4*>(p.y) + static_cast<std::size_t>(i) * (kWords / 4) + k);
    v[4 * k] = w.x;
    v[4 * k + 1] = w.y;
    v[4 * k + 2] = w.z;
    v[4 * k + 3] = w.w;
  }
  const int y = i / p.width, x = i % p.width;
#pragma unroll
  for (int row = 0; row < 2; ++row) {
    const auto at =
        static_cast<std::size_t>(2 * y + row) * static_cast<std::size_t>(p.width) + x;  // two texels
    const auto channels = [&](int c, int col) { return column(v[2 * c + row], v[2 * c + 2 + row], col); };
    uint4 flow = make_uint4(channels(0, 0), channels(2, 0), channels(0, 1), channels(2, 1));
    auto* const table = static_cast<uint4*>(p.flow) + at;
    if (p.add) {
      const uint4 before = *table;
      flow = make_uint4(sum(before.x, flow.x), sum(before.y, flow.y), sum(before.z, flow.z),
                        sum(before.w, flow.w));
    }
    *table = flow;
    static_cast<std::uint32_t*>(p.mask)[at] = v[8 + row];
    auto* const features = static_cast<uint4*>(p.features) + 2 * at;
#pragma unroll
    for (int col = 0; col < 2; ++col)
      features[col] = make_uint4(channels(5, col), channels(7, col), channels(9, col), channels(11, col));
  }
}

}  // namespace

cudaError_t launch_tables(const TablesParams& params, cudaStream_t stream) {
  const int pixels = params.height * params.width;
  tables<<<static_cast<unsigned>((pixels + kThreads - 1) / kThreads), kThreads, 0, stream>>>(params);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda::rife
