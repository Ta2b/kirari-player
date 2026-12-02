// Sonde MSVC : maximum, copie de tranche et fin de bloc de la référence.
#include <cstdint>

#include "gpu/nvidia/nets/span/fp8.cuh"
namespace sk = kirari::gpu::cuda::span_fp8_kernels;
using F16 = cutlass::half_t;
__global__ void probe_absmax(const __half* data, std::int64_t count, int* peak) {
  float best = 0.F;
  for (std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += static_cast<std::int64_t>(gridDim.x) * blockDim.x) {
    const float v = fabsf(__half2float(data[i]));
    best = isnan(best) || isnan(v) ? __int_as_float(0x7FC00000) : fmaxf(best, v);
  }
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float other = __shfl_xor_sync(0xFFFFFFFFU, best, offset);
    best = isnan(other) || isnan(best) ? __int_as_float(0x7FC00000) : fmaxf(best, other);
  }
  if ((threadIdx.x & 31) == 0) atomicMax(peak, __float_as_int(best));
}
__global__ void probe_copy(const __half* src, __half* dst, std::int64_t npix, int offset) {
  const std::int64_t idx = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= npix * 8) return;
  const std::int64_t pixel = idx / 8;
  const int part = static_cast<int>(idx % 8);
  *reinterpret_cast<uint4*>(dst + pixel * 256 + offset + part * 8) =
      *reinterpret_cast<const uint4*>(src + pixel * 64 + part * 8);
}
__global__ void __launch_bounds__(128)
    probe_end(__half* t, const __half* x, const __half* w1, const float* b1, std::int64_t npix) {
  __shared__ float ws[64 * 64];
  for (int i = static_cast<int>(threadIdx.x); i < 64 * 64; i += 128) ws[i] = __half2float(w1[i]);
  __syncthreads();
  const std::int64_t pixel = static_cast<std::int64_t>(blockIdx.x) * 128 + threadIdx.x;
  if (pixel >= npix) return;
  __half* tp = t + pixel * 64;
  const __half* xp = x + pixel * 64;
  float tv[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) tv[i] = __half2float(tp[i]);
  for (int o = 0; o < 64; ++o) {
    float acc = b1[o];
#pragma unroll
    for (int i = 0; i < 64; ++i) acc = fmaf(ws[o * 64 + i], tv[i], acc);
    tp[o] = __float2half((__half2float(tp[o]) + __half2float(xp[o])) * tanhf(acc));
  }
}
void probe_misc(cudaStream_t s) {
  probe_absmax<<<1, 32, 0, s>>>(nullptr, 0, nullptr);
  probe_copy<<<1, 32, 0, s>>>(nullptr, nullptr, 0, 0);
  probe_end<<<1, 128, 0, s>>>(nullptr, nullptr, nullptr, nullptr, 0);
}
