// What the kernels of GMFlow's transformer that keep one block per SM share
// (nets/gmflow/window_attention.cuh, nets/gmflow/project.cuh, nets/gmflow/dense.cuh): where 16 bytes of a row
// go in shared memory, the products of what other products left, the eight bits of a row, the norm and the
// residual, and the sums that an SM leaves to another (nets/gmflow/shares.h).
//
// The 128 outputs of a product that a norm follows are not in the order of the channels: those of a thread,
// by eights in memory, are two of each of four n8 tiles (nets/gmflow/resident_transformer.cu lays the weights
// out).
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/resident.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/nets/gmflow/shares.h"

namespace kirari::gpu::cuda::gmflow {

inline constexpr unsigned kThreads = kWarps * 32;

// The cards from the RTX 30 on, whose copies to shared memory go on by themselves (cp.async). An RTX 20 has
// 64 KB of it for a block, where they have about 100, and carries the copies in its registers.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
inline constexpr bool kAsync = false;
#else
inline constexpr bool kAsync = true;
#endif

__device__ __forceinline__ void barrier() {
  asm volatile("bar.sync 0;" ::: "memory");
}

// Sixteen bytes of a row, at a place that depends on the row: eight rows are read at once without conflict.
__device__ __forceinline__ std::uint32_t swizzled(std::uint32_t row_start, unsigned row, unsigned chunk) {
  return row_start + ((chunk ^ (row & 7)) << 4);
}

// --- Halves by pairs ---

__device__ __forceinline__ __half2 low(__half2 a, __half2 b) {
  return resident::as_half2(__byte_perm(resident::as_word(a), resident::as_word(b), 0x5410));
}
__device__ __forceinline__ __half2 high(__half2 a, __half2 b) {
  return resident::as_half2(__byte_perm(resident::as_word(a), resident::as_word(b), 0x7632));
}
__device__ __forceinline__ __half2 other(__half2 v, int lane) {
  return resident::as_half2(__shfl_xor_sync(0xffffffffU, resident::as_word(v), lane));
}

// An RTX 20 multiplies by eight inputs at a time: the halves of several products are done in turn, for the
// second one of a sum not to wait for the first.
inline constexpr int kHalves = kAsync ? 1 : 2;
__device__ __forceinline__ void multiply(std::uint32_t (&to)[2], const std::uint32_t (&a)[4],
                                         std::uint32_t b0, std::uint32_t b1, int half) {
  if constexpr (kAsync) {
    ptx::mma_f16(to, a, b0, b1);
  } else {
    const std::uint32_t of[2] = {a[2 * half], a[2 * half + 1]};
    ptx::mma_f16(to, of, half == 0 ? b0 : b1);
  }
}
// The A fragment k of what earlier products left: 16 rows × 16 channels, out of two n8 tiles.
template <typename Tiles>
__device__ __forceinline__ void multiply(std::uint32_t (&to)[2], const Tiles& a, int k, std::uint32_t b0,
                                         std::uint32_t b1, int half) {
  const std::uint32_t fragment[4] = {a[2 * k][0], a[2 * k][1], a[2 * k + 1][0], a[2 * k + 1][1]};
  multiply(to, fragment, b0, b1, half);
}

// --- Eight bits ---
//
// From −127 to 127, by the largest value of a row.

__device__ __forceinline__ __half2 size(std::uint32_t v) {
  return resident::as_half2(v & 0x7fff7fffU);
}
// 127 / the largest value, of two rows. That of a row of nearly nothing must stay a half.
__device__ __forceinline__ __half2 to_bytes(__half2 largest) {
  const float2 of = __half22float2(__hmax2(largest, __float2half2_rn(1.F / 256.F)));
  return __floats2half2_rn(127.F * ptx::inverse_fast(of.x), 127.F * ptx::inverse_fast(of.y));
}
// Four channels of a row, out of two words, times to_bytes() of the row. What a half between 1,024 and 2,048
// adds to 1,536 is an integer, whose last byte is that of its last bits.
__device__ __forceinline__ std::uint32_t bytes(std::uint32_t a, std::uint32_t b, __half2 by) {
  const auto rounded = [&](std::uint32_t v) {
    return resident::as_word(__hfma2(resident::as_half2(v), by, __float2half2_rn(1536.F)));
  };
  return __byte_perm(rounded(a), rounded(b), 0x6420);
}

// --- Norm and residual ---

inline constexpr std::uint32_t kNormBytes = 2 * 128 * 4;

struct Moments {
  float mean, inverse;  // 1 / √(variance + epsilon)
};
struct Statistics {
  float sum, squares;

  __device__ __forceinline__ void clear() { sum = squares = 0.F; }
  __device__ __forceinline__ void add(float2 v) {
    sum += v.x + v.y;
    squares = fmaf(v.x, v.x, fmaf(v.y, v.y, squares));
  }
  // Of a row, whose values four threads have added.
  __device__ __forceinline__ Moments moments(float epsilon) const {
    const float mean = ptx::quad_sum(sum) * (1.F / 128.F);
    return {mean, ptx::rsqrt_fast(fmaf(ptx::quad_sum(squares), 1.F / 128.F, fmaf(-mean, mean, epsilon)))};
  }
};

// Sixteen bytes of a row, c-th of those of the thread, from the n8 tiles 4c to 4c + 3 (pair(n): the values in
// the tile n): the norm, its scale and its offset, and the residual. scale: the shared memory of those of the
// thread, [4 times 32 channels][4 threads][4 pairs], gamma then beta.
template <typename Pair>
__device__ __forceinline__ uint4 normalized(const Pair& pair, Moments of, std::uint32_t scale, int c,
                                            uint4 residual) {
  const std::uint32_t before[4] = {residual.x, residual.y, residual.z, residual.w};
  std::uint32_t after[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint4 w = ptx::lds128(scale + static_cast<std::uint32_t>(16 * c + j) * 16);
    const float2 v = pair(4 * c + j), b = ptx::unpack_half2(before[j]);
    const float y0 = fmaf((v.x - of.mean) * of.inverse, __uint_as_float(w.x), b.x + __uint_as_float(w.z));
    const float y1 = fmaf((v.y - of.mean) * of.inverse, __uint_as_float(w.y), b.y + __uint_as_float(w.w));
    after[j] = resident::as_word(__floats2half2_rn(y0, y1));
  }
  return make_uint4(after[0], after[1], after[2], after[3]);
}

// --- Order of the instructions ---

// Zero, but the compiler only knows it once it has v (zero: a parameter of the kernel, always null). It
// starts all that depends on no product as early as it can, out of the loop if it may, and the registers run
// out: what is combined with a pin by an exclusive or waits for v.
__device__ __forceinline__ std::uint32_t pin(std::uint32_t v, std::uint32_t zero) {
  return v & zero;
}

// --- Sums from an SM to another ---
//
// An SM only waits for those before it, whose blocks were started before its own: what CUB's scan relies on.

inline constexpr int kLeftWords = 18;  // of 16 bytes, at most, for a thread
inline constexpr std::int64_t kLeftBytes = std::int64_t{kWarps} * 32 * kLeftWords * 16;  // for an SM

struct Handover {
  uint4* sums;      // [SM][warp][kLeftWords][32 lanes]
  unsigned* ready;  // [SM][warp]: 1 once its sums are there, 0 again once they are read

  __device__ __forceinline__ uint4* of(int sm) const {
    const unsigned warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    return sums + static_cast<std::int64_t>(static_cast<unsigned>(sm * kWarps) + warp) * (kLeftWords * 32) +
           lane;
  }
  __device__ __forceinline__ volatile unsigned* flag(int sm) const {
    return ready + static_cast<unsigned>(sm * kWarps) + threadIdx.x / 32;
  }
  // The sums of this SM are written.
  __device__ __forceinline__ void announce() const {
    __syncwarp();
    __threadfence();
    __syncwarp();
    if ((threadIdx.x & 31) == 0) *flag(static_cast<int>(blockIdx.x)) = 1;
  }
  __device__ __forceinline__ void await(int sm) const {
    while (*flag(sm) == 0) {
    }
    __threadfence();
  }
  __device__ __forceinline__ void taken(int sm) const {
    __syncwarp();
    if ((threadIdx.x & 31) == 0) *flag(sm) = 0;
  }
};

}  // namespace kirari::gpu::cuda::gmflow
