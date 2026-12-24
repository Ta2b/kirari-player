// What the resident convolutions share (kernels/conv/winograd.cuh, kernels/conv/strip.cuh;
// docs/cuda-kernels.md): the kernels whose weights stay in the registers of one block per SM, while the image
// goes through shared memory. The tiles of a launch shared between its blocks, a row of a ring, and halves by
// pairs and by fours.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/ring.h"
#include "gpu/nvidia/kernels/ptx.cuh"

namespace kirari::gpu::cuda::resident {

// Whether the code is that of an RTX 20: a block has 64 KB of shared memory at most, instead of 99, and
// cp.async is missing. The host has only one code for all the cards: it asks the device (kernels/card.h).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
inline constexpr bool kTuring = true;
#else
inline constexpr bool kTuring = false;
#endif

// The tiles of a block, out of all those the grid shares. In 32 bits: the products stay far below 2^32, and a
// 64-bit division would be felt at each launch.
struct Share {
  unsigned first, count;
};
__device__ __forceinline__ Share share(int tiles) {
  const unsigned all = static_cast<unsigned>(tiles), first = blockIdx.x * all / gridDim.x;
  return {first, (blockIdx.x + 1) * all / gridDim.x - first};
}

__device__ __forceinline__ unsigned Ring::at(int y) const {
  const auto from = static_cast<unsigned>(y - origin);
  return umin(from, from - static_cast<unsigned>(rows));
}

__device__ __forceinline__ bool within(int v, int end) {
  return static_cast<unsigned>(v) < static_cast<unsigned>(end);
}

// --- Halves by pairs and by fours ---

__device__ __forceinline__ __half2 as_half2(std::uint32_t v) {
  return *reinterpret_cast<const __half2*>(&v);
}
__device__ __forceinline__ std::uint32_t as_word(__half2 v) {
  return *reinterpret_cast<const std::uint32_t*>(&v);
}
struct Four {
  __half2 a, b;
};
__device__ __forceinline__ Four operator+(Four x, Four y) {
  return {__hadd2(x.a, y.a), __hadd2(x.b, y.b)};
}
__device__ __forceinline__ Four operator-(Four x, Four y) {
  return {__hsub2(x.a, y.a), __hsub2(x.b, y.b)};
}
// k · x + y
__device__ __forceinline__ Four fma(float k, Four x, Four y) {
  const __half2 f = __float2half2_rn(k);
  return {__hfma2(f, x.a, y.a), __hfma2(f, x.b, y.b)};
}
// A PReLU whose slope is between 0 and 1: max(x, slope · x). An RTX 20 has no maximum in halves, only by a
// detour through floats: there, x times the slope or one, by its sign.
__device__ __forceinline__ __half2 rectified(__half2 v, __half2 slope) {
#if __CUDA_ARCH__ >= 800
  return __hmax2(v, __hmul2(slope, v));
#else
  unsigned negative;
  asm("prmt.b32 %0, %1, %1, 0xbb99;" : "=r"(negative) : "r"(as_word(v)));  // the sign bits, spread
  return __hmul2(v, as_half2((as_word(slope) & negative) | (0x3c003c00U & ~negative)));
#endif
}
// v times a word or the other, by the sign of each half: a PReLU whose factors are the caller's.
__device__ __forceinline__ std::uint32_t by_sign(std::uint32_t v, std::uint32_t positive,
                                                 std::uint32_t negative) {
  unsigned below;
  asm("prmt.b32 %0, %1, %1, 0xbb99;" : "=r"(below) : "r"(v));  // the sign bits, spread
  return as_word(__hmul2(as_half2(v), as_half2((negative & below) | (positive & ~below))));
}
__device__ __forceinline__ Four rectified(Four v, __half2 slope) {
  return {rectified(v.a, slope), rectified(v.b, slope)};
}

// --- Shared memory, 8 bytes at a time ---

__device__ __forceinline__ void sts64(std::uint32_t at, std::uint32_t a, std::uint32_t b) {
  asm volatile("st.shared.v2.u32 [%0], {%1,%2};" ::"r"(at), "r"(a), "r"(b) : "memory");
}
__device__ __forceinline__ void sts64(std::uint32_t at, Four v) {
  sts64(at, as_word(v.a), as_word(v.b));
}
__device__ __forceinline__ uint2 lds64_words(std::uint32_t at) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(at));
  return v;
}
__device__ __forceinline__ Four lds64(std::uint32_t at) {
  const uint2 v = lds64_words(at);
  return {as_half2(v.x), as_half2(v.y)};
}
// 16 bytes from global to shared memory in the background, through L1 (what two warps share is read once);
// zeros if !ok.
__device__ __forceinline__ void copy16(std::uint32_t to, const void* from, bool ok) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(to), "l"(from), "r"(ok ? 16 : 0)
               : "memory");
}

}  // namespace kirari::gpu::cuda::resident
