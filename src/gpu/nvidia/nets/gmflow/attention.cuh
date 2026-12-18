#pragma once
// Kernels of the attention layers of the native GMFlow transformer (docs/engines.md), on the fragments of
// kernels/conv/conv.cuh (mma.sync m16n8k16, two m16n8k8 on sm_75; ldmatrix; cp.async from sm_80 on).
//
// The tokens are stored [batch][height · width][128] FP16. A layer is two launches:
// 1. qkv_kernel: the 128 → 384 GEMM (q, k, v at once), sums according to Acc. q is read in query at batch b,
//     k and v in keys at batch (b + key_shift) mod batch: in cross-attention, the other half of the batch, by
//     index, without a copy. Output [batch][tokens][384] FP16 (q | k | v).
// 2. attention_kernel: window attention, fused in the FlashAttention-2 manner. A block of 4 warps takes 64
//     queries of a window (16 per warp); the window's K and V go through tiles of 64 keys in shared memory
//     (cp.async, K and V each in its own buffer: the tile's V loads during S = QKᵀ, the next one's K during P
//     · V). S in FP16 mma with f32 sums, factor and mask in f32 (base 2: exp2), running maximum and sum in
//     registers, P rounded to FP16 for the P · V mma with f32 sums. Swin's shift is address arithmetic: token
//     t of window (wy, wx) is at ((wy · wh + t / ww + sh) mod H, (wx · ww + t mod ww + sw) mod W), the output
//     is written in place of its query; the mask compares the regions (three per axis, at the border minus
//     one window and at the border minus one shift) computed at load time. Epilogue without memory: O / l
//     rounded to FP16 becomes the A fragment of the 128 × 128 merge (weights packed for the mma, read from
//     L1), the LayerNorm runs over the row held by the four threads of a group (mean, then variance of the
//     deviations, in f32), then the residual (self) and a single FP16 write.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"

namespace kirari::gpu::cuda::gmflow_attention {

namespace cn = conv_native;
using cn::Acc;

inline constexpr int kD = 128;
inline constexpr int kQkv = 3 * kD;
inline constexpr int kThreads = 128;
inline constexpr int kRows = 64;        // queries of a block, keys of a tile, tokens of a GEMM block
inline constexpr int kLds = kD + 8;     // stride of a row in shared memory (without bank conflicts)
inline constexpr int kSteps = kD / 16;  // k step of 16 over the channels
inline constexpr int kPairs = kD / 16;  // pairs of n8 tiles over the channels
inline constexpr int kTileBytes = kRows * kLds * 2;
inline constexpr int kFastQueryRows = 48;
inline constexpr int kFastQueryThreads = 96;
inline constexpr int kFastQuerySmem = (kFastQueryRows + 32) * kLds * 2 + 32 * 4;
inline constexpr int kRegionShift = 28;
inline constexpr std::uint32_t kTokenMask = (1U << kRegionShift) - 1U;
inline constexpr int kSmemBytes = 2 * kTileBytes + kRows * 4;  // K, V and the keys' regions
inline constexpr float kLog2e = 1.4426950408889634F;

struct QkvParams {
  const __half* query = nullptr;  // [batch][tokens][128]
  const __half* keys = nullptr;
  __half* out = nullptr;     // [batch][tokens][384]
  const uint4* w = nullptr;  // three parts (q, k, v) of 128 outputs packed for the mma
  long tokens = 0;           // tokens of an image
  int batch = 0;
  int key_shift = 0;            // 0, or batch / 2 (cross-attention)
  const float* bias = nullptr;  // Propagation projection only, 128 outputs.
};

// The window geometry of a scale: height × width tokens per image, splits × splits windows of wh × ww, shift
// (sh, sw) zero outside the shifted layers.
struct Grid {
  int height = 0, width = 0;
  int splits = 1;
  int wh = 0, ww = 0;
  int sh = 0, sw = 0;
  int length = 0;  // wh · ww
  bool shifted = false;
};

struct AttnParams {
  const __half* qkv = nullptr;     // [batch][tokens][384]
  const __half* source = nullptr;  // residual [batch][tokens][128], null in cross-attention
  __half* out = nullptr;           // [batch][tokens][128]
  const uint4* merge = nullptr;    // 128 × 128 merge packed for the mma
  const float* gamma = nullptr;
  const float* beta = nullptr;
  Grid grid;
  long tokens = 0;
  float scale_log2 = 0.F;  // log2(e) / √d
  float mask_log2 = 0.F;   // the mask (-100) · log2(e)
  float eps = 1e-5F;
  bool skip_padding = false;
};

using ptx::cp_async_commit;
using ptx::cp_async_wait;
using ptx::half2_bits;
using ptx::ldmatrix4_trans;
using ptx::quad_sum;

// Token t of window window: its index in the image and its region in the shifted image (0 without shift).
__host__ __device__ __forceinline__ int token_of(const Grid& g, int window, int t, int& region) {
  const int wy = window / g.splits, wx = window - wy * g.splits;
  const int r = t / g.ww, c = t - r * g.ww;
  const int yr = wy * g.wh + r, xr = wx * g.ww + c;
  int y = yr + g.sh, x = xr + g.sw;
  if (y >= g.height) y -= g.height;
  if (x >= g.width) x -= g.width;
  region = 0;
  if (g.shifted) {
    const int ry = (yr >= g.height - g.wh ? 1 : 0) + (yr >= g.height - g.sh ? 1 : 0);
    const int rx = (xr >= g.width - g.ww ? 1 : 0) + (xr >= g.width - g.sw ? 1 : 0);
    region = ry * 3 + rx;
  }
  return y * g.width + x;
}

// The QKV GEMM: a block of 64 tokens and a part (q, k or v: blockIdx.y), 16 tokens per warp over the part's
// 128 outputs. The tokens in shared memory (cp.async), the weights read from L1.
template <Acc A, bool kProjection = false>
__global__ void __launch_bounds__(kThreads) qkv_kernel(QkvParams p) {
  __shared__ __align__(16) __half s[kRows * kLds];
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const long first = static_cast<long>(blockIdx.x) * kRows;
  const int part = static_cast<int>(blockIdx.y), batch = static_cast<int>(blockIdx.z);
  const int from_batch = part == 0 ? batch : (batch + p.key_shift) % p.batch;
  const __half* in = (part == 0 ? p.query : p.keys) + static_cast<long>(from_batch) * p.tokens * kD;
  const int chunk = static_cast<int>(threadIdx.x) & 15;
  for (int row = static_cast<int>(threadIdx.x) >> 4; row < kRows; row += kThreads / 16) {
    const bool ok = first + row < p.tokens;
    cn::cp_async16(cn::smem_u32(s + row * kLds + chunk * 8), ok ? in + (first + row) * kD + chunk * 8 : in,
                   ok);
  }
  cp_async_commit();
  cp_async_wait<0>();
  __syncthreads();
  cn::Frag<A> acc[2 * kPairs];
#pragma unroll
  for (int nt = 0; nt < 2 * kPairs; ++nt) acc[nt].clear();
  const std::uint32_t base =
      cn::smem_u32(s) + static_cast<std::uint32_t>(((warp * 16 + (lane & 15)) * kLds + (lane >> 4) * 8) * 2);
  const uint4* w = p.w + static_cast<long>(part) * kSteps * kPairs * 32 + lane;
#pragma unroll
  for (int ks = 0; ks < kSteps; ++ks) {
    std::uint32_t a[4];
    cn::ldmatrix4(a, base + static_cast<std::uint32_t>(ks * 32));
#pragma unroll
    for (int np = 0; np < kPairs; ++np) {
      const uint4 b = __ldg(w + (ks * kPairs + np) * 32);
      acc[2 * np].mma(a, b.x, b.y);
      acc[2 * np + 1].mma(a, b.z, b.w);
    }
#pragma unroll
    for (int nt = 0; nt < 2 * kPairs; ++nt) acc[nt].promote();
  }
  __syncthreads();  // the input tile is no longer read: it receives the output
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int nt = 0; nt < 2 * kPairs; ++nt)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float2 v = acc[nt].pair(h);
      if constexpr (kProjection) {
        const float2 b = __ldg(reinterpret_cast<const float2*>(p.bias + nt * 8 + 2 * t));
        v.x += b.x;
        v.y += b.y;
      }
      *reinterpret_cast<__half2*>(s + (warp * 16 + g + 8 * h) * kLds + nt * 8 + 2 * t) =
          cn::to_half2(v.x, v.y);
    }
  __syncthreads();
  constexpr int kOut = kProjection ? kD : kQkv;
  __half* out = p.out + static_cast<long>(batch) * p.tokens * kOut + part * kD;
  for (int row = static_cast<int>(threadIdx.x) >> 4; row < kRows; row += kThreads / 16) {
    if (first + row >= p.tokens) continue;
    *reinterpret_cast<uint4*>(out + (first + row) * kOut + chunk * 8) =
        *reinterpret_cast<const uint4*>(s + row * kLds + chunk * 8);
  }
}

template <bool Indexed>
__device__ __forceinline__ int attention_token(const Grid& g, int window, int t, const std::uint32_t* index,
                                               int& region) {
  if constexpr (Indexed) {
    const std::uint32_t entry = __ldg(index + static_cast<long>(window) * g.length + t);
    region = static_cast<int>(entry >> kRegionShift);
    return static_cast<int>(entry & kTokenMask);
  }
  return token_of(g, window, t, region);
}

// 64 rows of part part (0: q, 1: k, 2: v) of the tokens first.. of the window, in shared memory (stride
// kLds), zeros beyond the window. regions (non-null): each key's region, -1 beyond.
template <int Rows, int Threads, bool Indexed>
__device__ __forceinline__ void load_rows(__half* s, int* regions, const AttnParams& p, const __half* qkv,
                                          int window, int first, int part, const std::uint32_t* index) {
  const int chunk = static_cast<int>(threadIdx.x) & 15;
  for (int row = static_cast<int>(threadIdx.x) >> 4; row < Rows; row += Threads / 16) {
    const int t = first + row;
    const bool ok = t < p.grid.length;
    int region = -1;
    const int token = ok ? attention_token<Indexed>(p.grid, window, t, index, region) : 0;
    const __half* from = qkv + static_cast<long>(token) * kQkv + part * kD + chunk * 8;
    cn::cp_async16(cn::smem_u32(s + row * kLds + chunk * 8), from, ok);
    if (regions != nullptr && chunk == 0) regions[row] = ok ? region : -1;
  }
}

// S = Q Kᵀ of a tile for the warp's 16 queries: q the A fragments of Q (8 steps over the channels), sk the K
// tile.
template <int Groups>
__device__ __forceinline__ void scores(cn::Frag<Acc::kF32> (&s)[Groups], const std::uint32_t (&q)[kSteps][4],
                                       const __half* sk, int lane) {
#pragma unroll
  for (int nt = 0; nt < Groups; ++nt) s[nt].clear();
  // ldmatrix.x4: keys 16 · np + (lane / 16) · 8 + lane mod 8, channels 16 · ks + ((lane / 8) mod 2) · 8.
  const std::uint32_t base =
      cn::smem_u32(sk) +
      static_cast<std::uint32_t>((((lane >> 4) * 8 + (lane & 7)) * kLds + ((lane >> 3) & 1) * 8) * 2);
#pragma unroll
  for (int ks = 0; ks < kSteps; ++ks)
#pragma unroll
    for (int np = 0; np < Groups / 2; ++np) {
      std::uint32_t b[4];
      cn::ldmatrix4(b, base + static_cast<std::uint32_t>((np * 16 * kLds + ks * 16) * 2));
      s[2 * np].mma(q[ks], b[0], b[1]);
      s[2 * np + 1].mma(q[ks], b[2], b[3]);
    }
}

// The online softmax of a tile: factor and mask in base 2, maximum m and partial sum l of the thread (rows g
// and g + 8), O rescaled, P rounded to FP16 into the A fragments of the P · V mma (one MMA step per slice of
// 16 keys).
template <int KeyRows>
__device__ __forceinline__ void online_softmax(cn::Frag<Acc::kF32> (&s)[KeyRows / 8],
                                               cn::Frag<Acc::kF32> (&o)[2 * kPairs],
                                               std::uint32_t (&pa)[KeyRows / 16][4], float (&m)[2],
                                               float (&l)[2], const int (&qreg)[2], const int* kreg,
                                               const AttnParams& p, int lane) {
  const int t = lane & 3;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float x[KeyRows / 4];
    float top = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < KeyRows / 8; ++nt) {
      const float2 v = s[nt].pair(h);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int region = kreg[nt * 8 + 2 * t + e];
        float y = (e == 0 ? v.x : v.y) * p.scale_log2 + (region != qreg[h] ? p.mask_log2 : 0.F);
        y = region < 0 ? -INFINITY : y;
        x[2 * nt + e] = y;
        top = fmaxf(top, y);
      }
    }
    top = fmaxf(top, __shfl_xor_sync(0xffffffffU, top, 1));
    top = fmaxf(top, __shfl_xor_sync(0xffffffffU, top, 2));
    const float next = fmaxf(m[h], top);
    const float alpha = exp2f(m[h] - next);
    m[h] = next;
    float sum = 0.F;
#pragma unroll
    for (int i = 0; i < KeyRows / 4; ++i) {
      x[i] = exp2f(x[i] - next);
      sum += x[i];
    }
    l[h] = l[h] * alpha + sum;
#pragma unroll
    for (int nt = 0; nt < 2 * kPairs; ++nt) {
      o[nt].r[2 * h] *= alpha;
      o[nt].r[2 * h + 1] *= alpha;
    }
    // A fragment of P: step kk = n8 tiles 2kk (a0 row g, a1 row g + 8) and 2kk + 1 (a2, a3).
#pragma unroll
    for (int kk = 0; kk < KeyRows / 16; ++kk) {
      pa[kk][h] = half2_bits(x[4 * kk], x[4 * kk + 1]);
      pa[kk][2 + h] = half2_bits(x[4 * kk + 2], x[4 * kk + 3]);
    }
  }
}

// O += P V of a tile. ldmatrix.x4.trans: keys 16 · kk + ((lane / 8) mod 2) · 8 + lane mod 8, channels 16 · cp
// + (lane / 16) · 8; b0, b1 of n8 tile 2cp then of 2cp + 1.
template <int KeyRows>
__device__ __forceinline__ void accumulate_pv(cn::Frag<Acc::kF32> (&o)[2 * kPairs],
                                              const std::uint32_t (&pa)[KeyRows / 16][4], const __half* sv,
                                              int lane) {
  const std::uint32_t base =
      cn::smem_u32(sv) +
      static_cast<std::uint32_t>(((((lane >> 3) & 1) * 8 + (lane & 7)) * kLds + (lane >> 4) * 8) * 2);
#pragma unroll
  for (int kk = 0; kk < KeyRows / 16; ++kk)
#pragma unroll
    for (int cp = 0; cp < kPairs; ++cp) {
      std::uint32_t b[4];
      ldmatrix4_trans(b, base + static_cast<std::uint32_t>((kk * 16 * kLds + cp * 16) * 2));
      o[2 * cp].mma(pa[kk], b[0], b[1]);
      o[2 * cp + 1].mma(pa[kk], b[2], b[3]);
    }
}

// The scores outside the window are -inf and their weight is zero: the end is limited to the useful rows.
template <int KeyRows>
__device__ __forceinline__ void short_tile(bool active, const std::uint32_t (&q)[kSteps][4],
                                           cn::Frag<Acc::kF32> (&o)[2 * kPairs], float (&m)[2], float (&l)[2],
                                           const int (&qreg)[2], const int* kreg, const AttnParams& p,
                                           const __half* sk, const __half* sv, int lane) {
  cp_async_wait<1>();
  __syncthreads();
  std::uint32_t pa[KeyRows / 16][4];
  if (active) {
    cn::Frag<Acc::kF32> s[KeyRows / 8];
    scores(s, q, sk, lane);
    online_softmax<KeyRows>(s, o, pa, m, l, qreg, kreg, p, lane);
  }
  cp_async_wait<0>();
  __syncthreads();
  if (active) accumulate_pv<KeyRows>(o, pa, sv, lane);
}

// Normalized bound: the columns are processed in groups of 32. Each tile converts the previous rescaled
// denominator and the current reciprocal before the FP16 blend.
template <int KeyRows>
__device__ __forceinline__ void normalized_softmax(const cn::Frag<Acc::kF32> (&s)[KeyRows / 8],
                                                   std::uint32_t (&pa)[KeyRows / 16][4], float (&m)[2],
                                                   float (&l)[2], __half2 (&old_scale)[2],
                                                   __half2 (&new_scale)[2], const int (&qreg)[2],
                                                   const int* kreg, const AttnParams& p, int lane) {
  const int t = lane & 3;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float x[KeyRows / 4];
    float top = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < KeyRows / 8; ++nt) {
      const float2 v = s[nt].pair(h);
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int region = kreg[nt * 8 + 2 * t + e];
        float y = (e == 0 ? v.x : v.y) * p.scale_log2 + (region != qreg[h] ? p.mask_log2 : 0.F);
        y = region < 0 ? -INFINITY : y;
        x[2 * nt + e] = y;
        top = fmaxf(top, y);
      }
    }
    top = fmaxf(top, __shfl_xor_sync(0xffffffffU, top, 1));
    top = fmaxf(top, __shfl_xor_sync(0xffffffffU, top, 2));
    const float next = fmaxf(m[h], top);
    const float previous = l[h] * exp2f(m[h] - next);
    m[h] = next;
    float sum = 0.F;
#pragma unroll
    for (int i = 0; i < KeyRows / 4; ++i) {
      x[i] = exp2f(x[i] - next);
      sum += x[i];
    }
    l[h] = previous + quad_sum(sum);
    old_scale[h] = cn::to_half2(previous, previous);
    const float inv = 1.F / l[h];
    new_scale[h] = cn::to_half2(inv, inv);
#pragma unroll
    for (int kk = 0; kk < KeyRows / 16; ++kk) {
      pa[kk][h] = half2_bits(x[4 * kk], x[4 * kk + 1]);
      pa[kk][2 + h] = half2_bits(x[4 * kk + 2], x[4 * kk + 3]);
    }
  }
}

template <int KeyRows>
__device__ __forceinline__ void normalized_pv(cn::Frag<Acc::kF16> (&o)[2 * kPairs],
                                              const std::uint32_t (&pa)[KeyRows / 16][4],
                                              const __half2 (&old_scale)[2], const __half2 (&new_scale)[2],
                                              const __half* sv, int lane) {
  const std::uint32_t base =
      cn::smem_u32(sv) +
      static_cast<std::uint32_t>(((((lane >> 3) & 1) * 8 + (lane & 7)) * kLds + (lane >> 4) * 8) * 2);
#pragma unroll
  for (int cp = 0; cp < kPairs; ++cp) {
    cn::Frag<Acc::kF16> z[2];
    z[0].clear();
    z[1].clear();
#pragma unroll
    for (int kk = 0; kk < KeyRows / 16; ++kk) {
      std::uint32_t b[4];
      ldmatrix4_trans(b, base + static_cast<std::uint32_t>((kk * 16 * kLds + cp * 16) * 2));
      z[0].mma(pa[kk], b[0], b[1]);
      z[1].mma(pa[kk], b[2], b[3]);
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        auto& output = *reinterpret_cast<__half2*>(&o[2 * cp + j].r[h]);
        const auto local = *reinterpret_cast<const __half2*>(&z[j].r[h]);
        output = __hmul2(__hfma2(output, old_scale[h], local), new_scale[h]);
      }
    }
  }
}

// The epilogue: O / l in FP16, merge, LayerNorm, residual, write. tokens: the index in the image of rows g
// and g + 8 of the warp (-1: beyond the window).
template <Acc A, Acc PV>
__device__ __forceinline__ void finish(cn::Frag<PV> (&o)[2 * kPairs], const float (&l)[2],
                                       const int (&tokens)[2], const AttnParams& p, int batch, int lane) {
  const float inv[2] = {1.F / quad_sum(l[0]), 1.F / quad_sum(l[1])};
  std::uint32_t oa[kSteps][4];
#pragma unroll
  for (int ks = 0; ks < kSteps; ++ks)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if constexpr (PV == Acc::kF16) {
        oa[ks][h] = o[2 * ks].r[h];
        oa[ks][2 + h] = o[2 * ks + 1].r[h];
      } else {
        oa[ks][h] = half2_bits(o[2 * ks].r[2 * h] * inv[h], o[2 * ks].r[2 * h + 1] * inv[h]);
        oa[ks][2 + h] = half2_bits(o[2 * ks + 1].r[2 * h] * inv[h], o[2 * ks + 1].r[2 * h + 1] * inv[h]);
      }
    }
  cn::Frag<A> y[2 * kPairs];
#pragma unroll
  for (int nt = 0; nt < 2 * kPairs; ++nt) y[nt].clear();
  const uint4* w = p.merge + lane;
#pragma unroll
  for (int ks = 0; ks < kSteps; ++ks) {
#pragma unroll
    for (int np = 0; np < kPairs; ++np) {
      const uint4 b = __ldg(w + (ks * kPairs + np) * 32);
      y[2 * np].mma(oa[ks], b.x, b.y);
      y[2 * np + 1].mma(oa[ks], b.z, b.w);
    }
#pragma unroll
    for (int nt = 0; nt < 2 * kPairs; ++nt) y[nt].promote();
  }
  // The Half result of merge before the FP32 statistics of LayerNorm: the roundings of the former TensorRT
  // path.
  if constexpr (A != Acc::kF16) {
#pragma unroll
    for (auto& tile : y) {
#pragma unroll
      for (float& value : tile.r) value = __half2float(__float2half_rn(value));
    }
  }
  const int t = lane & 3;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float sum = 0.F;
#pragma unroll
    for (int nt = 0; nt < 2 * kPairs; ++nt) sum += y[nt].pair(h).x + y[nt].pair(h).y;
    const float mean = quad_sum(sum) * (1.F / kD);
    float var = 0.F;
#pragma unroll
    for (int nt = 0; nt < 2 * kPairs; ++nt) {
      const float2 v = y[nt].pair(h);
      var += (v.x - mean) * (v.x - mean) + (v.y - mean) * (v.y - mean);
    }
    const float rstd = rsqrtf(quad_sum(var) * (1.F / kD) + p.eps);
    if (tokens[h] < 0) continue;
    const long at = (static_cast<long>(batch) * p.tokens + tokens[h]) * kD + 2 * t;
#pragma unroll
    for (int nt = 0; nt < 2 * kPairs; ++nt) {
      const int c = nt * 8;
      const float2 v = y[nt].pair(h);
      const float2 ga = __ldg(reinterpret_cast<const float2*>(p.gamma + c + 2 * t));
      const float2 be = __ldg(reinterpret_cast<const float2*>(p.beta + c + 2 * t));
      float2 r = make_float2((v.x - mean) * rstd * ga.x + be.x, (v.y - mean) * rstd * ga.y + be.y);
      if constexpr (A == Acc::kF16) {
        const auto round_half = [](float x) { return __half2float(__float2half_rn(x)); };
        const float x = round_half((v.x - mean) * rstd);
        const float y = round_half((v.y - mean) * rstd);
        r = make_float2(round_half(fmaf(x, ga.x, be.x)), round_half(fmaf(y, ga.y, be.y)));
      }
      if (p.source != nullptr) {
        const float2 src = __half22float2(__ldg(reinterpret_cast<const __half2*>(p.source + at + c)));
        r.x += src.x;
        r.y += src.y;
      }
      *reinterpret_cast<__half2*>(p.out + at + c) = cn::to_half2(r.x, r.y);
    }
  }
}

// Two blocks per multiprocessor on sm_120: without this floor, CUDA 13.4's ptxas targets three blocks there
// (168 registers) and spills 16 bytes; with it, 254 registers and nothing in local memory. The other
// architectures fit without spilling with their own choice, which an explicit floor would change (even at one
// block, ptxas then goes up to 254 registers).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#define KIRARI_GMFLOW_ATTN_BOUNDS __launch_bounds__(kThreads, 2)
#else
#define KIRARI_GMFLOW_ATTN_BOUNDS __launch_bounds__(kThreads)
#endif

__device__ __forceinline__ void short_attention_tail(int tail, bool active,
                                                     const std::uint32_t (&q)[kSteps][4],
                                                     cn::Frag<Acc::kF32> (&o)[2 * kPairs], float (&m)[2],
                                                     float (&l)[2], const int (&qreg)[2], const int* kreg,
                                                     const AttnParams& p, const __half* sk, const __half* sv,
                                                     int lane) {
  if (tail <= 16)
    short_tile<16>(active, q, o, m, l, qreg, kreg, p, sk, sv, lane);
  else
    short_tile<32>(active, q, o, m, l, qreg, kreg, p, sk, sv, lane);
}

// blockIdx.x covers the tile's queries, blockIdx.y the window and blockIdx.z the batch.
template <Acc A, bool Normalized, int QueryRows, int Threads, bool Indexed = false>
__device__ __forceinline__ void attention(const AttnParams& p, unsigned char* smem_raw,
                                          const std::uint32_t* index = nullptr) {
  static_assert(QueryRows == 16 * (Threads / 32));
  constexpr int KeyRows = Normalized ? 32 : kRows;
  auto* sk = reinterpret_cast<__half*>(smem_raw);
  __half* sv = sk + KeyRows * kLds;
  int* kreg = reinterpret_cast<int*>(sv + QueryRows * kLds);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int window = static_cast<int>(blockIdx.y), batch = static_cast<int>(blockIdx.z);
  const int first = static_cast<int>(blockIdx.x) * QueryRows;
  // The gains are measured on Ada. The other architectures keep the full tiles.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  const bool skip_padding = !Normalized && p.skip_padding;
#else
  constexpr bool skip_padding = false;
#endif
  // The warps outside the window still take part in the block's copies and barriers.
  const bool active = (!skip_padding && !Indexed && QueryRows == kRows) || first + warp * 16 < p.grid.length;
  const __half* qkv = p.qkv + static_cast<long>(batch) * p.tokens * kQkv;
  // Q in V's buffer, K of the first tile in its own; Q goes into registers.
  load_rows<QueryRows, Threads, Indexed>(sv, nullptr, p, qkv, window, first, 0, index);
  cp_async_commit();
  load_rows<KeyRows, Threads, Indexed>(sk, kreg, p, qkv, window, 0, 1, index);
  cp_async_commit();
  cp_async_wait<1>();
  __syncthreads();
  std::uint32_t q[kSteps][4];
  if (active) {
    const std::uint32_t base =
        cn::smem_u32(sv) +
        static_cast<std::uint32_t>(((warp * 16 + (lane & 15)) * kLds + (lane >> 4) * 8) * 2);
#pragma unroll
    for (int ks = 0; ks < kSteps; ++ks) cn::ldmatrix4(q[ks], base + static_cast<std::uint32_t>(ks * 32));
  }
  int qreg[2], tokens[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int t = first + warp * 16 + (lane >> 2) + 8 * h;
    qreg[h] = 0;
    tokens[h] = t < p.grid.length ? attention_token<Indexed>(p.grid, window, t, index, qreg[h]) : -1;
  }
  __syncthreads();  // Q is in registers: V's buffer is free
  load_rows<KeyRows, Threads, Indexed>(sv, nullptr, p, qkv, window, 0, 2, index);
  cp_async_commit();
  cn::Frag<Normalized ? Acc::kF16 : Acc::kF32> o[2 * kPairs];
#pragma unroll
  for (int nt = 0; nt < 2 * kPairs; ++nt) o[nt].clear();
  float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.F, 0.F};
  const int tiles = (p.grid.length + KeyRows - 1) / KeyRows;
  const int tail = p.grid.length % KeyRows;
  const bool short_last = skip_padding && tail > 0 && tail <= 32;
  const int full_tiles = tiles - static_cast<int>(short_last);
#pragma unroll 1
  for (int j = 0; j < full_tiles; ++j) {
    cp_async_wait<1>();  // K of tile j (V may still be coming)
    __syncthreads();
    std::uint32_t pa[KeyRows / 16][4];
    __half2 old_scale[2], new_scale[2];
    if (active) {
      cn::Frag<Acc::kF32> s[KeyRows / 8];
      scores(s, q, sk, lane);
      if constexpr (Normalized)
        normalized_softmax<KeyRows>(s, pa, m, l, old_scale, new_scale, qreg, kreg, p, lane);
      else
        online_softmax<KeyRows>(s, o, pa, m, l, qreg, kreg, p, lane);
    }
    __syncthreads();  // K and the tile's regions are no longer read
    const bool more = j + 1 < tiles;
    if (more) {
      load_rows<KeyRows, Threads, Indexed>(sk, kreg, p, qkv, window, (j + 1) * KeyRows, 1, index);
      cp_async_commit();
      cp_async_wait<1>();  // V of tile j
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();
    if (active) {
      if constexpr (Normalized)
        normalized_pv<KeyRows>(o, pa, old_scale, new_scale, sv, lane);
      else
        accumulate_pv<KeyRows>(o, pa, sv, lane);
    }
    __syncthreads();  // the tile's V is no longer read
    if (more) {
      load_rows<KeyRows, Threads, Indexed>(sv, nullptr, p, qkv, window, (j + 1) * KeyRows, 2, index);
      cp_async_commit();
    }
  }
  if constexpr (!Normalized) {
    if (short_last) short_attention_tail(tail, active, q, o, m, l, qreg, kreg, p, sk, sv, lane);
  }
  if (active) finish<A>(o, l, tokens, p, batch, lane);
}

// The other shapes keep the 64-query tiles.
template <Acc A, bool Normalized = false>
__global__ void KIRARI_GMFLOW_ATTN_BOUNDS attention_kernel(AttnParams p) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  attention<A, Normalized, kRows, kThreads>(p, smem_raw);
}

}  // namespace kirari::gpu::cuda::gmflow_attention
