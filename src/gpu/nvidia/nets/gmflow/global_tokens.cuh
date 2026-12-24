// The tokens of GMFlow's global matching and of the propagation of its flow in 8 bits, as queries and as keys
// (nets/gmflow/windows.h), for nets/gmflow/global_sums.cuh. Matching compares the tokens as they are; the
// propagation, two projections of them.
//
// Eight bits would leave twice the error of the f16 products on a matching (docs/cuda-kernels.md). Most of
// what a rounded key e adds to the score q · k is q · e, and the keys that matter to a query resemble it: k ·
// e is taken off all the scores of the key, for nothing in the loop. What is left is that of the difference
// between the two. In a propagation, whose queries are not its keys, that place takes the offset b of the
// queries: b · k. Its other offsets add the same to a whole row of scores, which the softmax does not see.
//
// A block has a tile of 32 tokens of an image.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/nets/gmflow/block.cuh"
#include "gpu/nvidia/nets/gmflow/windows.h"

namespace kirari::gpu::cuda::gmflow {

// A tile of keys, then their values: [32][x, y] FP32.
inline constexpr std::uint32_t kKeyTileBytes = kPackedBytes + kTile * 8;

struct GlobalTokensParams {
  const uint4* tokens;  // [2][token][128] FP16
  uint4* q;             // [2][tile], packed
  uint4* k;             // the same, with the values: the places of the tokens, or their flows
  // Of a propagation: the flows, [2][token]; the weights of the queries then of the keys, [2][64 outputs]
  // [8 k16 tiles][4 times 2 n8 tiles][32 lanes]; the offsets of the queries, [128].
  const float2* flow;
  const uint4* weights;
  const float* offset;
  int count, width;  // the tokens of an image, of its rows
  float score;       // of q · k
  float reference;   // of the exponentials (nets/gmflow/global_sums.cuh)
};

// The rows of tokens or of results, 16 bytes apart from one to the next.
template <bool kProjects>
inline constexpr std::uint32_t kTokenLine = (kProjects ? 2 : 1) * 256 + 16;
template <bool kProjects>
inline constexpr std::uint32_t kGlobalTokensBytes = kTile * kTokenLine<kProjects>;

__device__ __forceinline__ float2 place_of(int token, int width) {
  const int y = token / width;
  return make_float2(static_cast<float>(token - y * width), static_cast<float>(y));
}

// Sixteen rows of the tile by 64 of the 256 outputs, in f16: their eight bits lose more.
__device__ __forceinline__ void project_tile(const GlobalTokensParams& p, std::uint32_t shared) {
  constexpr std::uint32_t kLine = kTokenLine<true>;
  const unsigned warp = threadIdx.x / 32, lane = threadIdx.x & 31, half = warp / 4, outputs = warp % 4;
  const std::uint32_t from = shared + (16 * half + lane % 16) * kLine + lane / 16 * 16;
  std::uint32_t sums[8][2];
#pragma unroll
  for (auto& s : sums) s[0] = s[1] = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    std::uint32_t a[4];
    ptx::ldmatrix4(a, from + static_cast<std::uint32_t>(k) * 32);
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const uint4 w = __ldg(p.weights + ((outputs * 8 + static_cast<unsigned>(k)) * 4 + n) * 32 + lane);
      ptx::mma_f16(sums[2 * n], a, w.x, w.y);
      ptx::mma_f16(sums[2 * n + 1], a, w.z, w.w);
    }
  }
  barrier();  // the tokens are no longer read
  const std::uint32_t to = shared + (16 * half + lane / 4) * kLine + outputs * 128 + lane % 4 * 4;
#pragma unroll
  for (int n = 0; n < 8; ++n)
#pragma unroll
    for (int r = 0; r < 2; ++r)
      asm volatile("st.shared.u32 [%0], %1;" ::"r"(to + static_cast<std::uint32_t>(r) * 8 * kLine +
                                                   static_cast<std::uint32_t>(n) * 16),
                   "r"(sums[n][r])
                   : "memory");
  barrier();
}

// Sixteen channels of a row in 8 bits, by a thread; the largest of the row, that eight threads share, makes
// their scale.
class EightBits {
 public:
  __device__ __forceinline__ explicit EightBits(std::uint32_t from) {
    const uint4 a = ptx::lds128(from), b = ptx::lds128(from + 16);
    const std::uint32_t v[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    __half2 top = __float2half2_rn(1.F / 256.F);  // a row of nearly nothing: its inverse must stay a half
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v_[i] = resident::as_half2(v[i]);
      top = __hmax2(top, resident::as_half2(v[i] & 0x7fff7fffU));
    }
    const float2 of = __half22float2(top);
    float largest = fmaxf(of.x, of.y);
#pragma unroll
    for (int lane = 1; lane < 8; lane *= 2)
      largest = fmaxf(largest, __shfl_xor_sync(0xffffffffU, largest, lane));
    const __half2 inverse = __float2half2_rn(127.F * ptx::inverse_fast(largest));
    scale_ = ptx::inverse_fast(__half22float2(inverse).x);
#pragma unroll
    for (int i = 0; i < 8; ++i) rounded_[i] = __hfma2(v_[i], inverse, __float2half2_rn(kZero));
  }
  __device__ __forceinline__ float scale() const { return scale_; }
  // Four channels: the last bits of the halves between 1,024 and 2,048 are those of an integer.
  __device__ __forceinline__ std::uint32_t bytes(int i) const {
    return __byte_perm(resident::as_word(rounded_[2 * i]), resident::as_word(rounded_[2 * i + 1]), 0x6420);
  }
  // Over the row: Σ v · (v − rounded v).
  __device__ __forceinline__ float own_error() const {
    float sum = 0.F;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 v = __half22float2(v_[i]), r = __half22float2(rounded_[i]);
      sum += v.x * fmaf(kZero - r.x, scale_, v.x) + v.y * fmaf(kZero - r.y, scale_, v.y);
    }
    return over_row(sum);
  }
  // Over the row: Σ v · b, b: the sixteen of the thread.
  __device__ __forceinline__ float against(const float* b) const {
    float sum = 0.F;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float2 v = __half22float2(v_[i]);
      sum = fmaf(v.x, __ldg(b + 2 * i), fmaf(v.y, __ldg(b + 2 * i + 1), sum));
    }
    return over_row(sum);
  }

 private:
  static constexpr float kZero = 1536.F;

  __device__ __forceinline__ static float over_row(float v) {
#pragma unroll
    for (int lane = 1; lane < 8; lane *= 2) v += __shfl_xor_sync(0xffffffffU, v, lane);
    return v;
  }

  __half2 v_[8], rounded_[8];
  float scale_;
};

// blockIdx.x: the tile; blockIdx.y: the image. kProjects: for a propagation.
template <bool kProjects>
static __global__ void __launch_bounds__(kThreads) pack_tokens(GlobalTokensParams p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800  // sm_75 has no cp.async
  extern __shared__ unsigned char memory[];
  constexpr std::uint32_t kLine = kTokenLine<kProjects>;
  const std::uint32_t shared = ptx::smem_u32(memory);
  const int first = static_cast<int>(blockIdx.x) * kTile;
  const std::int64_t image = blockIdx.y, tile = image * gridDim.x + blockIdx.x;
#pragma unroll
  for (unsigned half = 0; half < 2; ++half) {
    const unsigned row = threadIdx.x / 16 + 16 * half, chunk = threadIdx.x % 16;
    const int token = first + static_cast<int>(row);
    const bool there = token < p.count;
    ptx::cp_async16(shared + row * kLine + chunk * 16,
                    p.tokens + (image * p.count + (there ? token : 0)) * 16 + chunk, there);
  }
  ptx::cp_async_wait_all();
  barrier();
  if constexpr (kProjects) project_tile(p, shared);

  const unsigned row = threadIdx.x / 8, chunk = threadIdx.x % 8;
  const int token = first + static_cast<int>(row);
  const bool there = token < p.count;
  const std::uint32_t mine = shared + row * kLine + chunk * 32;
  const EightBits k(mine + (kProjects ? 256 : 0));
  uint4* const keys = p.k + tile * (kKeyTileBytes / 16);
  keys[chunk * kTile + row] = make_uint4(k.bytes(0), k.bytes(1), k.bytes(2), k.bytes(3));
  const float extra = kProjects ? k.against(p.offset + chunk * 16) : k.own_error();
  if (chunk == 0) {
    auto* const pair = reinterpret_cast<float*>(keys + kPackedScales + row / 2);
    pair[row % 2] = k.scale();
    pair[row % 2 + 2] = there ? fmaf(extra, p.score, -p.reference) : -INFINITY;
    float2 value = make_float2(0.F, 0.F);
    if (there) value = kProjects ? p.flow[image * p.count + token] : place_of(token, p.width);
    reinterpret_cast<float2*>(keys + kPackedBytes / 16)[row] = value;
  }

  const auto write_queries = [&](const EightBits& q) {
    uint4* const to = p.q + tile * (kPackedBytes / 16);
    auto* const words = reinterpret_cast<std::uint32_t*>(to + (row / 16 * 4 + chunk / 2) * 32 + row % 8 * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) words[4 * i + 2 * (chunk % 2) + row / 8 % 2] = q.bytes(i);
    if (chunk == 0) reinterpret_cast<float*>(to + kPackedScales)[row % 8 * 4 + row / 8] = p.score * q.scale();
  };
  if constexpr (kProjects)
    write_queries(EightBits(mine));
  else
    write_queries(k);
#endif
}

}  // namespace kirari::gpu::cuda::gmflow
