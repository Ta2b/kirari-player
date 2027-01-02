// GMFlow's global matching and flow propagation (kernels.h): each token against all the tokens of the other
// image (or of its own for the propagation), softmax shares kept in FP32 per row of threads. Reference:
// GMFlow (arXiv 2111.13680).
#include <cstdint>
#include <limits>

#include "gpu/nvidia/nets/gmflow/kernels.h"
#include "gpu/nvidia/nets/gmflow/propagation.cuh"

namespace kirari::gpu::cuda {
namespace {

namespace gp = gmflow_propagation;
namespace cn = conv_native;

struct Params {
  const __half* query;
  const __half* keys;
  const float2* values;  // Null for matching: the values are the coordinates.
  float2* out;
  int width;
  int tokens;
};

constexpr float kScale = gp::kLog2e / 11.313708498984761F;  // 1/√128, in base 2.

// Loads a tile of tokens, zeros beyond the grid. The stride is that of score().
__device__ __forceinline__ void issue_tile(__half* shared, const __half* input, int begin, int tokens) {
  const int chunk = static_cast<int>(threadIdx.x) & 15;
  for (int row = static_cast<int>(threadIdx.x) >> 4; row < gp::kRows; row += gp::kThreads / 16) {
    const bool valid = begin + row < tokens;
    const auto token = static_cast<std::int64_t>(valid ? begin + row : 0);
    cn::cp_async16(cn::smem_u32(shared + row * gp::kLds + chunk * 8), input + token * gp::kD + chunk * 8,
                   valid);
  }
  gp::cp_async_commit();
}

struct Row {
  float max_score = -INFINITY;
  float denominator = 0.F;
  float x = 0.F;
  float y = 0.F;
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ std::uint32_t pack_s8x4(float a, float b, float c, float d) {
  const auto q = [](float x) -> std::uint32_t {
    return static_cast<std::uint32_t>(max(-127, min(127, __float2int_rn(x)))) & 0xffU;
  };
  return q(a) | (q(b) << 8U) | (q(c) << 16U) | (q(d) << 24U);
}

// Quantizes a 64x128 FP16 tile from shared memory into XOR-swizzled INT8 s8 bytes with per-row scales.
// Uses 2 threads per token across 128 threads.
__device__ __forceinline__ void quantize_tile_s8(const __half* src_fp16, std::int8_t* dst_s8,
                                                 float* dst_scale, float scale_mul, int tid) {
  const int tok = tid >> 1;
  const int half_id = tid & 1;
  const __half* const row = src_fp16 + tok * gp::kLds + half_id * 64;
  uint4 raw[8];
  __half2 max2 = __float2half2_rn(0.F);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    raw[i] = *reinterpret_cast<const uint4*>(row + i * 8);
    const auto* const h2 = reinterpret_cast<const __half2*>(&raw[i]);
#pragma unroll
    for (int j = 0; j < 4; ++j) max2 = __hmax2(max2, __habs2(h2[j]));
  }
  float amax = fmaxf(__low2float(max2), __high2float(max2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffU, amax, 1));
  const bool nonzero = amax > 0.F;
  const float scale = nonzero ? (amax * (1.F / 127.F)) : 0.F;
  const float inv = nonzero ? (127.F * ptx::inverse_fast(amax)) : 0.F;
  if (half_id == 0) dst_scale[tok] = scale * scale_mul;
  const std::uint32_t s8_base = cn::smem_u32(dst_s8) + static_cast<std::uint32_t>(tok * gp::kD);
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const auto* const p0 = reinterpret_cast<const __half2*>(&raw[2 * c]);
    const auto* const p1 = reinterpret_cast<const __half2*>(&raw[2 * c + 1]);
    const float2 f0 = __half22float2(p0[0]), f1 = __half22float2(p0[1]);
    const float2 f2 = __half22float2(p0[2]), f3 = __half22float2(p0[3]);
    const float2 f4 = __half22float2(p1[0]), f5 = __half22float2(p1[1]);
    const float2 f6 = __half22float2(p1[2]), f7 = __half22float2(p1[3]);
    const uint4 packed = make_uint4(pack_s8x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv),
                                    pack_s8x4(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv),
                                    pack_s8x4(f4.x * inv, f4.y * inv, f5.x * inv, f5.y * inv),
                                    pack_s8x4(f6.x * inv, f6.y * inv, f7.x * inv, f7.y * inv));
    const int col16 = half_id * 4 + c;
    ptx::sts128(s8_base + static_cast<std::uint32_t>((col16 ^ (tok & 7)) << 4), packed);
  }
}

__device__ __forceinline__ void score_s8(std::uint32_t (&s)[8][4], const std::uint32_t (&q)[4][4],
                                         const std::int8_t* sk, int lane) {
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0U;
  const std::uint32_t base = cn::smem_u32(sk);
  const int r_base = (lane >> 4) * 8 + (lane & 7);
  const int c_bit = (lane >> 3) & 1;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks)
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      std::uint32_t b[4];
      const int r = np * 16 + r_base;
      const int col16 = 2 * ks + c_bit;
      cn::ldmatrix4(b, base + static_cast<std::uint32_t>(r * gp::kD + ((col16 ^ (r & 7)) << 4)));
      ptx::mma_s8(s[2 * np], q[ks], b[0], b[1]);
      ptx::mma_s8(s[2 * np + 1], q[ks], b[2], b[3]);
    }
}

__device__ __forceinline__ void accumulate_s8(Row& row, const std::uint32_t (&scores)[8][4],
                                              const float* k_scale, const float2* values, float sq, int left,
                                              int h, int lane) {
  const int t = lane & 3;
  float s[16];
  float top = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int key0 = 8 * nt + 2 * t;
    s[2 * nt] = key0 < left ? static_cast<float>(static_cast<int>(scores[nt][2 * h])) * sq * k_scale[key0]
                            : -INFINITY;
    s[2 * nt + 1] =
        key0 + 1 < left ? static_cast<float>(static_cast<int>(scores[nt][2 * h + 1])) * sq * k_scale[key0 + 1]
                        : -INFINITY;
    top = fmaxf(top, fmaxf(s[2 * nt], s[2 * nt + 1]));
  }
  const float next = fmaxf(row.max_score, ptx::quad_max(top));
  const float alpha = row.max_score == -INFINITY ? 0.F : ptx::exp2_fast(row.max_score - next);
  row.max_score = next;
  row.denominator *= alpha;
  row.x *= alpha;
  row.y *= alpha;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int key0 = 8 * nt + 2 * t;
    const float4 v = *reinterpret_cast<const float4*>(values + key0);
    const float w0 = key0 < left ? ptx::exp2_fast(s[2 * nt] - next) : 0.F;
    const float w1 = key0 + 1 < left ? ptx::exp2_fast(s[2 * nt + 1] - next) : 0.F;
    row.denominator += w0 + w1;
    row.x += w0 * v.x + w1 * v.z;
    row.y += w0 * v.y + w1 * v.w;
  }
}

// S = Q Kᵀ of a tile for the warp's 16 queries: q the A fragments of Q (8 steps over the channels), sk the K
// tile.
#endif
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 800
template <int Groups>
__device__ __forceinline__ void score(cn::Frag<cn::Acc::kF32> (&s)[Groups],
                                      const std::uint32_t (&q)[gp::kSteps][4], const __half* sk, int lane) {
#pragma unroll
  for (int nt = 0; nt < Groups; ++nt) s[nt].clear();
  // ldmatrix.x4: keys 16 · np + (lane / 16) · 8 + lane mod 8, channels 16 · ks + ((lane / 8) mod 2) · 8.
  const std::uint32_t base =
      cn::smem_u32(sk) +
      static_cast<std::uint32_t>((((lane >> 4) * 8 + (lane & 7)) * gp::kLds + ((lane >> 3) & 1) * 8) * 2);
#pragma unroll
  for (int ks = 0; ks < gp::kSteps; ++ks)
#pragma unroll
    for (int np = 0; np < Groups / 2; ++np) {
      std::uint32_t b[4];
      cn::ldmatrix4(b, base + static_cast<std::uint32_t>((np * 16 * gp::kLds + ks * 16) * 2));
      s[2 * np].mma(q[ks], b[0], b[1]);
      s[2 * np + 1].mma(q[ks], b[2], b[3]);
    }
}

// Four threads of a row keep their FP32 shares of the denominator and the two numerators.
__device__ __forceinline__ void accumulate(Row& row, const cn::Frag<cn::Acc::kF32> (&scores)[8],
                                           const float2* values, int left, int h, int lane) {
  const int t = lane & 3;
  float s[16];
  float top = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const float2 v = scores[nt].pair(h);
    const int key = 8 * nt + 2 * t;
    s[2 * nt] = key < left ? v.x * kScale : -INFINITY;
    s[2 * nt + 1] = key + 1 < left ? v.y * kScale : -INFINITY;
    top = fmaxf(top, fmaxf(s[2 * nt], s[2 * nt + 1]));
  }
  const float next = fmaxf(row.max_score, ptx::quad_max(top));
  const float alpha = row.max_score == -INFINITY ? 0.F : ptx::exp2_fast(row.max_score - next);
  row.max_score = next;
  row.denominator *= alpha;
  row.x *= alpha;
  row.y *= alpha;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int key0 = 8 * nt + 2 * t;
    const float4 v = *reinterpret_cast<const float4*>(values + key0);
    const float w0 = key0 < left ? ptx::exp2_fast(s[2 * nt] - next) : 0.F;
    const float w1 = key0 + 1 < left ? ptx::exp2_fast(s[2 * nt + 1] - next) : 0.F;
    row.denominator += w0 + w1;
    row.x += w0 * v.x + w1 * v.z;
    row.y += w0 * v.y + w1 * v.w;
  }
}
#endif

__device__ __forceinline__ float2 coords(int token, int width) {
  const int y = token / width;
  return make_float2(static_cast<float>(token - y * width), static_cast<float>(y));
}

template <bool kPropagation>
__global__ void __launch_bounds__(gp::kThreads) global_kernel(Params p) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const int direction = static_cast<int>(blockIdx.y);
  const int first = static_cast<int>(blockIdx.x) * gp::kRows;
  const auto plane = static_cast<std::int64_t>(p.tokens) * gp::kD;
  const __half* q = p.query + direction * plane;
  const __half* k = p.keys + (kPropagation ? direction : direction ^ 1) * plane;
  Row row[2];

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  __shared__ __align__(16) __half k_fp16[2][gp::kRows * gp::kLds];
  __shared__ __align__(16) std::int8_t k_s8[gp::kRows * gp::kD];
  __shared__ float k_scale[gp::kRows];
  __shared__ __align__(16) float2 values[gp::kRows];

  issue_tile(k_fp16[0], q, first, p.tokens);
  gp::cp_async_wait<0>();
  __syncthreads();
  quantize_tile_s8(k_fp16[0], k_s8, k_scale, kScale, tid);
  __syncthreads();

  std::uint32_t query[4][4];
  const std::uint32_t q_base = cn::smem_u32(k_s8);
  const int qr = warp * 16 + (lane & 15);
  const int q_hi = lane >> 4;
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const int col16 = 2 * ks + q_hi;
    cn::ldmatrix4(query[ks], q_base + static_cast<std::uint32_t>(qr * gp::kD + ((col16 ^ (qr & 7)) << 4)));
  }
  const float sq[2] = {k_scale[warp * 16 + (lane >> 2)], k_scale[warp * 16 + (lane >> 2) + 8]};
  __syncthreads();

  int buf = 0;
  issue_tile(k_fp16[0], k, 0, p.tokens);
  for (int from = 0; from < p.tokens; from += gp::kRows) {
    const bool has_next = (from + gp::kRows < p.tokens);
    if (has_next) issue_tile(k_fp16[buf ^ 1], k, from + gp::kRows, p.tokens);
    if (has_next)
      gp::cp_async_wait<1>();
    else
      gp::cp_async_wait<0>();
    __syncthreads();
    quantize_tile_s8(k_fp16[buf], k_s8, k_scale, 1.F, tid);
    if (tid < gp::kRows) {
      const int key = from + tid;
      float2 v = make_float2(0.F, 0.F);
      if (key < p.tokens) {
        if constexpr (kPropagation)
          v = p.values[static_cast<std::int64_t>(direction) * p.tokens + key];
        else
          v = coords(key, p.width);
      }
      values[tid] = v;
    }
    __syncthreads();
    std::uint32_t scores[8][4];
    score_s8(scores, query, k_s8, lane);
    const int left = p.tokens - from;
    accumulate_s8(row[0], scores, k_scale, values, sq[0], left, 0, lane);
    accumulate_s8(row[1], scores, k_scale, values, sq[1], left, 1, lane);
    __syncthreads();
    buf ^= 1;
  }
#else
  __shared__ __align__(16) __half shared[gp::kRows * gp::kLds];
  __shared__ __align__(16) float2 values[gp::kRows];
  issue_tile(shared, q, first, p.tokens);
  gp::cp_async_wait<0>();
  __syncthreads();
  std::uint32_t query[gp::kSteps][4];
  const auto base = cn::smem_u32(shared) +
                    static_cast<std::uint32_t>(((warp * 16 + (lane & 15)) * gp::kLds + (lane >> 4) * 8) * 2);
#pragma unroll
  for (int step = 0; step < gp::kSteps; ++step)
    cn::ldmatrix4(query[step], base + static_cast<std::uint32_t>(step * 32));
  __syncthreads();

  for (int from = 0; from < p.tokens; from += gp::kRows) {
    issue_tile(shared, k, from, p.tokens);
    gp::cp_async_wait<0>();
    if (tid < gp::kRows) {
      const int key = from + tid;
      float2 v = make_float2(0.F, 0.F);
      if (key < p.tokens) {
        if constexpr (kPropagation)
          v = p.values[static_cast<std::int64_t>(direction) * p.tokens + key];
        else
          v = coords(key, p.width);
      }
      values[tid] = v;
    }
    __syncthreads();
    cn::Frag<cn::Acc::kF32> scores[8];
    score(scores, query, shared, lane);
    const int left = p.tokens - from;
    accumulate(row[0], scores, values, left, 0, lane);
    accumulate(row[1], scores, values, left, 1, lane);
    __syncthreads();
  }
#endif
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const float denom = ptx::quad_sum(row[h].denominator);
    const float nx = ptx::quad_sum(row[h].x);
    const float ny = ptx::quad_sum(row[h].y);
    const int token = first + 16 * warp + (lane >> 2) + 8 * h;
    if ((lane & 3) != 0 || token >= p.tokens) continue;
    const float inv_denom = ptx::inverse_fast(denom);
    float2 flow = make_float2(nx * inv_denom, ny * inv_denom);
    if constexpr (!kPropagation) {
      const float2 origin = coords(token, p.width);
      flow.x -= origin.x;
      flow.y -= origin.y;
    }
    p.out[static_cast<std::int64_t>(direction) * p.tokens + token] = flow;
  }
}

bool aligned(const void* p, std::size_t bytes) {
  return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % bytes == 0;
}

template <bool kPropagation>
cudaError_t launch(cudaStream_t stream, const void* query, const void* keys, const void* flow, int height,
                   int width, void* out) {
  const auto tokens = static_cast<std::int64_t>(height) * width;
  if (height < 1 || width < 1 || tokens > std::numeric_limits<int>::max() - gp::kRows ||
      !aligned(query, 16) || !aligned(keys, 16) || !aligned(out, alignof(float2)) ||
      (kPropagation && (!aligned(flow, alignof(float2)) || flow == out)) || query == out || keys == out)
    return cudaErrorInvalidValue;
  const Params params{.query = static_cast<const __half*>(query),
                      .keys = static_cast<const __half*>(keys),
                      .values = static_cast<const float2*>(flow),
                      .out = static_cast<float2*>(out),
                      .width = width,
                      .tokens = static_cast<int>(tokens)};
  const auto blocks = static_cast<unsigned>((params.tokens + gp::kRows - 1) / gp::kRows);
  global_kernel<kPropagation><<<dim3(blocks, 2), gp::kThreads, 0, stream>>>(params);
  return cudaGetLastError();
}

}  // namespace

cudaError_t launch_gmflow_global_match(cudaStream_t stream, const void* tokens, int height, int width,
                                       void* flow) {
  return launch<false>(stream, tokens, tokens, nullptr, height, width, flow);
}

cudaError_t launch_gmflow_global_propagate(cudaStream_t stream, const void* query, const void* keys,
                                           const void* flow, int height, int width, void* out) {
  return launch<true>(stream, query, keys, flow, height, width, out);
}

}  // namespace kirari::gpu::cuda
