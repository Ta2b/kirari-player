#pragma once
// PTX wrappers shared by the native kernels: address and copies to shared memory (cp.async from sm_80 on; on
// sm_75, load then store, and the waits do nothing), shared memory reads and ldmatrix fragments of the
// m16n8k16 mma, halves in pairs and the warp reductions. Each kernel family takes them over with using.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

namespace kirari::gpu::cuda::ptx {

__device__ __forceinline__ std::uint32_t smem_u32(const void* p) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void sts128(std::uint32_t addr, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

// 16-byte copy to shared memory (zeros if !ok). The wait only holds for the thread: the callers place the
// __syncthreads that follows.
__device__ __forceinline__ void cp_async16(std::uint32_t dst, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0)
               : "memory");
#else
  sts128(dst, ok ? __ldg(static_cast<const uint4*>(src)) : make_uint4(0U, 0U, 0U, 0U));
#endif
}
__device__ __forceinline__ void cp_async_wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
// Wait until at most N groups remain in flight.
template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
#endif
}

// 16 bytes asked for here: a load of the compiler's own may sink down to the first use of its value, behind
// the copies and the barriers that follow it.
__device__ __forceinline__ uint4 ldg128(const uint4* at) {
  uint4 v;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(at));
  return v;
}

// 16 bytes on their way to shared memory while the warp goes on: ask() starts the copy, bring() ends it. From
// sm_80 on, cp.async does it alone, and the waits above tell when it is over. On sm_75 they stop by the
// registers; there without a source, bring() may write anything.
class Copy16 {
 public:
  __device__ __forceinline__ void ask(std::uint32_t to, const void* from) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    cp_async16(to, from, true);
#else
    v_ = ldg128(static_cast<const uint4*>(from));
#endif
  }
  __device__ __forceinline__ void bring(std::uint32_t to) const {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
    sts128(to, v_);
#endif
  }

 private:
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
  uint4 v_;
#endif
};

// The 32 bytes around at come to the L2 in the background, if ok.
__device__ __forceinline__ void prefetch_l2(const void* at, bool ok) {
  asm volatile("{ .reg .pred p;\n setp.ne.u32 p, %0, 0;\n @p prefetch.global.L2 [%1]; }" ::"r"(ok ? 1U : 0U),
               "l"(at));
}

__device__ __forceinline__ uint4 lds128(std::uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(addr)
               : "memory");
  return v;
}

__device__ __forceinline__ void ldmatrix4(std::uint32_t (&a)[4], std::uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(addr)
               : "memory");
}
// Two of the four: the sixteen first lanes give their addresses.
__device__ __forceinline__ void ldmatrix2(std::uint32_t (&a)[2], std::uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
               : "=r"(a[0]), "=r"(a[1])
               : "r"(addr)
               : "memory");
}
__device__ __forceinline__ void ldmatrix4_trans(std::uint32_t (&a)[4], std::uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
               : "r"(addr)
               : "memory");
}

// d += a · b of an m16n8k16 tile, sums in f16 (two words: row g then g + 8, columns 2t and 2t + 1) or in f32
// (four floats). On sm_75, two m16n8k8 (a0 a1 / b0: k 0-7; a2 a3 / b1: k 8-15), same fragments.
__device__ __forceinline__ void mma_f16(std::uint32_t (&d)[2], const std::uint32_t (&a)[4], std::uint32_t b0,
                                        std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(b0));
  asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}
__device__ __forceinline__ void mma_f32(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                        std::uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(b0));
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

// d += a · b of an m16n8k32 tile of 8-bit numbers, sums in 32 bits: the fragments of m16n8k16, four
// consecutive numbers in place of two halves. From sm_80 on.
__device__ __forceinline__ void mma_s8(std::uint32_t (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                       std::uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Two of these tiles side by side, b: b0 and b1 of the first, then of the second. sm_75 only has wmma for
// them, 16 × 16 outputs by sixteen inputs, whose registers hold what those of mma do.
__device__ __forceinline__ void mma_s8(std::uint32_t (&d)[2][4], const std::uint32_t (&a)[4],
                                       const std::uint32_t (&b)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  mma_s8(d[0], a, b[0], b[1]);
  mma_s8(d[1], a, b[2], b[3]);
#else
#pragma unroll
  for (int k = 0; k < 2; ++k)
    asm("wmma.mma.sync.aligned.m16n16k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, "
        "{%10,%11}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[0][2]), "+r"(d[0][3]), "+r"(d[1][0]), "+r"(d[1][1]),
          "+r"(d[1][2]), "+r"(d[1][3])
        : "r"(a[2 * k]), "r"(a[2 * k + 1]), "r"(b[k]), "r"(b[2 + k]));
#endif
}

// --- FP8 E4M3 (Ada sm_89+) ---
//
// Hardware-verified on sm_89: cvt_f16x2_to_e4m3x2(lo, hi) and cvt_f32x4_to_e4m3x4(a0, a1, a2, a3) pack
// [a0, a1, a2, a3] into bytes [0, 1, 2, 3]. QMMA.16832.F16.E4M3 runs at 2× HMMA.16816.F16 and 4×
// HMMA.16816.F32 on GeForce Ada (86.81 TFLOPS measured on RTX 4050 Laptop).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ std::uint32_t cvt_f16x2_to_e4m3x2(std::uint32_t lo, std::uint32_t hi) {
  std::uint16_t a, b;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(a) : "r"(lo));
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(b) : "r"(hi));
  return static_cast<std::uint32_t>(a) | (static_cast<std::uint32_t>(b) << 16U);
}
__device__ __forceinline__ std::uint32_t cvt_f32x4_to_e4m3x4(float a0, float a1, float a2, float a3) {
  std::uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(a1), "f"(a0));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(a3), "f"(a2));
  return static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16U);
}
__device__ __forceinline__ void mma_fp8_f16(std::uint32_t (&d)[2], const std::uint32_t (&a)[4],
                                            std::uint32_t b0, std::uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_fp8_f32(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                            std::uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// The same over eight inputs, k 0-7: half of the time.
__device__ __forceinline__ void mma_f16(std::uint32_t (&d)[2], const std::uint32_t (&a)[2], std::uint32_t b) {
  asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(b));
}
__device__ __forceinline__ void mma_f32(float (&d)[4], const std::uint32_t (&a)[2], std::uint32_t b) {
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(b));
}

// --- Approximate functions ---
//
// One instruction each, right to about 22 bits, subnormals taken as zero: where the exact function adds a
// slow path the inputs never need.

__device__ __forceinline__ float log2_fast(float x) {
  float r;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float exp2_fast(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float inverse_fast(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float sqrt_fast(float x) {
  float r;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float rsqrt_fast(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float tanh_fast(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  float r;
  asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
#else
  return tanhf(x);
#endif
}

// --- Halves in pairs ---

// Two halves stored in a word, as float.
__device__ __forceinline__ float2 unpack_half2(std::uint32_t bits) {
  __half2 v;
  *reinterpret_cast<std::uint32_t*>(&v) = bits;
  return __half22float2(v);
}

// Two values in FP16, clamped to the largest finite value: an overflowed f16 sum, or the gate, does not come
// out as infinity. A NaN comes out as +65504 (fminf returns the number when one operand is NaN), not as NaN
// nor as zero: kept so, since a test on each conversion would cost the hot kernels an instruction for a value
// no finite input produces; a NaN upstream shows as a saturated feature, not as a silent zero.
__device__ __forceinline__ __half2 to_half2(float lo, float hi) {
  constexpr float kMax = 65504.F;
  return __floats2half2_rn(fmaxf(fminf(lo, kMax), -kMax), fmaxf(fminf(hi, kMax), -kMax));
}

// The same, stored in a word.
__device__ __forceinline__ std::uint32_t half2_bits(float lo, float hi) {
  const __half2 h = to_half2(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

// The warp reductions of the native kernels, written once: a change of order (for reproducibility) is made
// here. Every lane of the warp takes part, outside points included.

// The sum over the four threads of a group (same g = lane / 4, one row of an m16n8 tile): lane ^ 1 first,
// then lane ^ 2; each thread comes out with the sum.
__device__ __forceinline__ float quad_sum(float v) {
  v += __shfl_xor_sync(0xffffffffU, v, 1);
  return v + __shfl_xor_sync(0xffffffffU, v, 2);
}

// The maximum over the four threads of a group, in the same order.
__device__ __forceinline__ float quad_max(float v) {
  v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, 1));
  return fmaxf(v, __shfl_xor_sync(0xffffffffU, v, 2));
}

// The sum over the warp by butterfly (lane ^ 16, ^ 8, ^ 4, ^ 2, ^ 1): every lane comes out with the same sum.
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) v += __shfl_xor_sync(0xffffffffU, v, m);
  return v;
}

// The sum over the warp by halves (lane + 16, + 8, + 4, + 2, + 1): lane 0 comes out with the sum, the other
// lanes with partial sums.
__device__ __forceinline__ float warp_sum_down(float v) {
#pragma unroll
  for (int s = 16; s >= 1; s >>= 1) v += __shfl_down_sync(0xffffffffU, v, s);
  return v;
}

}  // namespace kirari::gpu::cuda::ptx
