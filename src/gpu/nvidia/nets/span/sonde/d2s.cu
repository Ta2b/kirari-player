// Sonde MSVC : DepthToSpace avec un tableau __half local relu en uint2.
#include <cstdint>

#include "gpu/nvidia/nets/span/fp8.cuh"
namespace sk = kirari::gpu::cuda::span_fp8_kernels;
using F16 = cutlass::half_t;
__global__ void probe_d2s(const __half* in, __half* out, int h, int w) {
  const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= h * w * 12) return;
  const int c = idx % 3, bh = (idx / 3) % 4, pix = idx / 12;
  const int y = pix / w, x = pix % w;
  const __half* p = in + static_cast<size_t>(pix) * 48 + static_cast<size_t>(c * 16 + bh * 4);
  __half o[4];
#pragma unroll
  for (int bw = 0; bw < 4; ++bw) o[bw] = p[bw];
  *reinterpret_cast<uint2*>(
      out +
      (static_cast<size_t>(c) * static_cast<size_t>(4 * h) + static_cast<size_t>(4 * y + bh)) *
          static_cast<size_t>(4 * w) +
      static_cast<size_t>(4 * x)) = *reinterpret_cast<uint2*>(o);
}
void probe_d2s_launch(cudaStream_t s) {
  probe_d2s<<<1, 32, 0, s>>>(nullptr, nullptr, 1, 1);
}
