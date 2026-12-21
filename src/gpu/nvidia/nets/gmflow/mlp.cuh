// Sections: MLP kernels; Compact MLP.
//
// The fused MLP of the cross-attention layers of the native GMFlow transformer: out = x + LayerNorm(W2 ·
// GELU(W1 · [x, message])), per token, 128 channels, hidden layer of hidden channels (1024), without bias in
// the two GEMMs, exact GELU (erf), LayerNorm with learnt scale and shift: what the exported graph does, which
// onnx/gmflow_mlp.h checks node by node.
//
// A block of W warps takes 16 · W tokens: [x, message] (256 FP16 channels) in shared memory, loaded once.
// Each warp holds 16 tokens. For each slice of 64 channels of the hidden layer: H = X · W1 (mma.sync
// m16n8k16, sums A), GELU in f32 rounded to FP16 directly into the A fragments of the next mma (the m16n8
// output of two neighbouring tiles is the m16k16 A fragment: neither shared nor global memory), then O += H ·
// W2. O (16 tokens × 128 channels in f32 per warp) stays in registers until the end: LayerNorm of each row
// (the four threads of a row reduced by __shfl_xor), residual read from the x tile in shared memory, FP16
// rounding, write in whole rows. The hidden layer is never written.
//
// The weights go through a ring of three 4 KB stages in shared memory (cp.async), shared by the block's
// warps: L2 only gives them once per block. nets/gmflow/mlp_net.cu packs them into a stream of stages in the
// order the kernel takes them: for each slice, 8 stages of W1 (two k steps of 16 inputs × 4 pairs of n8 tiles
// × 32 lanes) then 4 stages of W2 (one k step × 8 pairs × 32 lanes); one uint4 per lane and per pair, b0 and
// b1 of the two tiles, the order of the B fragments of conv_native::accumulate.
//
// Small grids (the eighth at half flow: 30 blocks): the hidden layer is split between splits blocks
// (blockIdx.y), each writes its share of O in f32 into partial, and finish_kernel sums the shares in a fixed
// order (deterministic), then does LayerNorm and the residual.
//
// Sums (Acc of kernels/conv/conv.cuh): nets/gmflow/mlp_net.cu instantiates kF32, and kF16 for fast GMFlow
// (sm 8.9, the first layers of the quarter, gpu::kStrictPrecision off); kMixed would carry into f32 every
// four k steps of the first GEMM and at the end of each slice of the second (promote).

#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"

// --- MLP kernels ---

namespace kirari::gpu::cuda::gmflow_mlp {

namespace cn = conv_native;
using cn::Acc;

inline constexpr int kChannels = 128;          // C
inline constexpr int kIn = 2 * kChannels;      // [x, message]
inline constexpr int kHiddenTile = 64;         // hidden channels per slice
inline constexpr int kRows = 16;               // tokens per warp
inline constexpr int kLdx = kIn + 8;           // stride of a tile row (ldmatrix without bank conflicts)
inline constexpr int kK1 = kIn / 16;           // k steps of the first GEMM
inline constexpr int kNP1 = kHiddenTile / 16;  // pairs of n8 tiles of H
inline constexpr int kK2 = kHiddenTile / 16;   // k steps of the second GEMM per slice
inline constexpr int kNP2 = kChannels / 16;    // pairs of n8 tiles of O
inline constexpr int kTiles = kChannels / 8;   // n8 tiles of O
inline constexpr int kStageVec = 256;          // uint4 per stage (4 KB)
inline constexpr int kStages = 3;              // stages of the ring
inline constexpr int kW1Stages = kK1 / 2;      // two k steps of W1 per stage
inline constexpr int kChunkStages = kW1Stages + kK2;
inline constexpr float kInvSqrt2 = 0.70710678118654752F;
static_assert(2 * kNP1 * 32 == kStageVec && kNP2 * 32 == kStageVec,
              "one stage: 2 steps of W1 or 1 step of W2");

// The shape of a block of Warps warps.
template <int Warps>
struct Block {
  static constexpr int kThreads = Warps * 32;
  static constexpr int kTokens = Warps * kRows;
  static constexpr int kTileBytes = kTokens * kLdx * 2;
  static constexpr int kSmemBytes = kTileBytes + kStages * kStageVec * 16;
  static constexpr int kWideSmemBytes = kTileBytes + 4 * kStageVec * 16;
};

struct Params {
  const __half* x = nullptr;        // [tokens][128] FP16: the source (the residual)
  const __half* message = nullptr;  // [tokens][128] FP16: the attention's output, after its LayerNorm
  __half* out = nullptr;            // [tokens][128] FP16; may be x (each block reads its tile before writing)
  long tokens = 0;
  int hidden = 0;                // multiple of kHiddenTile
  int splits = 1;                // shares of the hidden layer (blockIdx.y)
  float* partial = nullptr;      // splits > 1: [splits][tokens][128] f32
  const uint4* w = nullptr;      // the layer's stream of stages (nets/gmflow/mlp_net.cu)
  const float* gamma = nullptr;  // LayerNorm, 128 values each
  const float* beta = nullptr;
  float eps = 1e-5F;
};

using ptx::cp_async_commit;
using ptx::cp_async_wait;
using ptx::half2_bits;
using ptx::quad_sum;

// The [x, message] tile of tokens [t0, t0 + Tokens): row r, channels 0-127 = x, 128-255 = message; zeros
// beyond tokens.
template <int Threads, int Tokens>
__device__ __forceinline__ void load_tokens(__half* s, const Params& p, long t0) {
  constexpr int kChunks = kIn / 8;  // 16-byte packets per row
  const std::uint32_t base = cn::smem_u32(s);
  for (int i = static_cast<int>(threadIdx.x); i < Tokens * kChunks; i += Threads) {
    const int r = i / kChunks, c = i - r * kChunks;
    const long token = t0 + r;
    const bool ok = token < p.tokens;
    const __half* from = c < kChunks / 2 ? p.x + token * kChannels + c * 8
                                         : p.message + token * kChannels + (c - kChunks / 2) * 8;
    cn::cp_async16(base + static_cast<std::uint32_t>((r * kLdx + c * 8) * 2), ok ? from : p.x, ok);
  }
}

// The weight ring: stages [next, end) of the stream remain to be launched.
struct Ring {
  const uint4* w;
  uint4* slots;
  int next;
  int end;
};

// Launches stage next into its place (a cp.async group, empty beyond the end: the count stays regular).
template <int Threads>
__device__ __forceinline__ void issue(Ring& r) {
  if (r.next < r.end) {
    const uint4* from = r.w + static_cast<long>(r.next) * kStageVec;
    const std::uint32_t to = cn::smem_u32(r.slots + (r.next % kStages) * kStageVec);
    for (int i = static_cast<int>(threadIdx.x); i < kStageVec; i += Threads)
      cn::cp_async16(to + static_cast<std::uint32_t>(i * 16), from + i, true);
  }
  cp_async_commit();
  ++r.next;
}

// Stage q, ready for all threads; stage q + 2 leaves into the place of q - 1, which all have finished.
template <int Threads>
__device__ __forceinline__ const uint4* acquire(Ring& r, int q) {
  cp_async_wait<kStages - 2>();
  __syncthreads();
  issue<Threads>(r);
  return r.slots + (q % kStages) * kStageVec;
}

// The wide ring uses two slots of two stages. The old slot is only reused after the rendezvous point that
// publishes the next one; one copy stays in flight during the computation.
template <int Threads, bool Interleaved = false>
__device__ __forceinline__ void issue_wide(Ring& r) {
  if (r.next == r.end) return;
  constexpr int kVectors = 2 * kStageVec;
  const std::uint32_t to = cn::smem_u32(r.slots + (r.next & 1) * kVectors);
  if constexpr (Interleaved) {
    // Two slices of W1 are interleaved in the original packet; the copy fetches two stages of the same slice.
    // The W2 stages stay contiguous.
    constexpr int kGroups = kChunkStages / 2;
    const int pair = r.next / (2 * kGroups);
    const int chunk = (r.next / kGroups) & 1;
    const int step = r.next % kGroups;
    const bool w1 = step < kW1Stages / 2;
    const int first = pair * (2 * kChunkStages) +
                      (w1 ? 4 * step + chunk : 2 * kW1Stages + kK2 * chunk + 2 * (step - kW1Stages / 2));
    const auto* from = r.w + first * kStageVec;
    const auto* other = from + (w1 ? 2 : 1) * kStageVec;
    for (int i = static_cast<int>(threadIdx.x); i < kStageVec; i += Threads) {
      cn::cp_async16(to + static_cast<std::uint32_t>(i * 16), from + i, true);
      cn::cp_async16(to + static_cast<std::uint32_t>((i + kStageVec) * 16), other + i, true);
    }
  } else {
    const uint4* from = r.w + static_cast<long>(r.next) * kVectors;
    for (int i = static_cast<int>(threadIdx.x); i < kVectors; i += Threads)
      cn::cp_async16(to + static_cast<std::uint32_t>(i * 16), from + i, true);
  }
  cp_async_commit();
  ++r.next;
}

template <int Threads, bool Interleaved = false>
__device__ __forceinline__ const uint4* acquire_wide(Ring& r, int q) {
  cp_async_wait<0>();
  __syncthreads();
  issue_wide<Threads, Interleaved>(r);
  return r.slots + (q & 1) * (2 * kStageVec);
}

// A W1 stage: k steps 2i and 2i + 1 of H = X · W1. a_base: the lane's ldmatrix address (row lane % 16 of the
// warp, half-K lane / 16); slot: the stage in shared memory.
template <Acc A>
__device__ __forceinline__ void gemm1_stage(cn::Frag<A> (&h)[2 * kNP1], std::uint32_t a_base,
                                            const uint4* slot, int i, int lane) {
#pragma unroll
  for (int kl = 0; kl < 2; ++kl) {
    std::uint32_t a[4];
    cn::ldmatrix4(a, a_base + static_cast<std::uint32_t>((2 * i + kl) * 16 * 2));
#pragma unroll
    for (int np = 0; np < kNP1; ++np) {
      const uint4 b = slot[(kl * kNP1 + np) * 32 + lane];
      h[2 * np].mma(a, b.x, b.y);
      h[2 * np + 1].mma(a, b.z, b.w);
    }
  }
}

using InputStage = std::uint32_t[2][4];

__device__ __forceinline__ void load_input_stage(InputStage& a, std::uint32_t a_base, int i) {
#pragma unroll
  for (int kl = 0; kl < 2; ++kl)
    cn::ldmatrix4(a[kl], a_base + static_cast<std::uint32_t>((2 * i + kl) * 16 * 2));
}

template <Acc A>
__device__ __forceinline__ void gemm1_stage(cn::Frag<A> (&h)[2 * kNP1], const InputStage& a,
                                            const uint4* slot, int lane) {
#pragma unroll
  for (int kl = 0; kl < 2; ++kl) {
#pragma unroll
    for (int np = 0; np < kNP1; ++np) {
      const uint4 b = slot[(kl * kNP1 + np) * 32 + lane];
      h[2 * np].mma(a[kl], b.x, b.y);
      h[2 * np + 1].mma(a[kl], b.z, b.w);
    }
  }
}

// The graph's exact GELU: x · (erf(x / √2) + 1) · 0.5.
__device__ __forceinline__ float half_round(float v) {
  return __half2float(__float2half_rn(v));
}

// Abramowitz–Stegun approximation 7.1.25 between the two Half boundaries of the reference engine.
__device__ __forceinline__ float erf_fast(float z) {
  const float denom = fmaf(fabsf(z), 0.470470011F, 1.F);
  float t, exp;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(t) : "f"(denom));
  const float power = (z * z) * (-1.4426950216F);
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exp) : "f"(power));
  const float polynomial = fmaf(t, fmaf(t, -0.7478556037F, 0.09587980062F), -0.3480240107F);
  return copysignf(fmaf(t * polynomial, exp, 1.F), z);
}

template <Acc A>
__device__ __forceinline__ float gelu(float v) {
  if constexpr (A == Acc::kF16) {
    const float z = half_round(v * 0.70703125F);
    return half_round(.5F * v) * half_round(1.F + half_round(erf_fast(z)));
  }
  return 0.5F * v * (1.F + erff(v * kInvSqrt2));
}

// The operations between Half values give exactly the same codes as their f32 → Half boundaries. The
// polynomial keeps its f32 operations, and the half2_bits limits stay applied at the write.
__device__ __forceinline__ std::uint32_t gelu_half2(std::uint32_t bits) {
  const __half2 x = *reinterpret_cast<const __half2*>(&bits);
  const auto splat = [](float v) { return __floats2half2_rn(v, v); };
  const float2 z = __half22float2(__hmul2_rn(x, splat(0.70703125F)));
  const __half2 e = __floats2half2_rn(erf_fast(z.x), erf_fast(z.y));
  const __half2 a = __hadd2_rn(splat(1.F), e);
  const __half2 scaled = __hmul2_rn(x, splat(.5F));
  const __half2 product = __hmul2_rn(scaled, a);
  const __half2 clamped = __hmax2(__hmin2(product, splat(65504.F)), splat(-65504.F));
  return *reinterpret_cast<const std::uint32_t*>(&clamped);
}

// GELU of H, rounded to FP16, stored in the A fragments of H · W2: k step j takes tiles 2j (k channels 2t, 2t
// + 1: a0 row g, a1 row g + 8) and 2j + 1 (k channels 2t + 8, 2t + 9: a2, a3).
template <Acc A>
__device__ __forceinline__ void gelu_stage(const cn::Frag<A> (&h)[2 * kNP1], int j, std::uint32_t (&a)[4]) {
#pragma unroll
  for (int half = 0; half < 2; ++half) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
    if constexpr (A == Acc::kF16) {
      a[2 * half] = gelu_half2(h[2 * j + half].r[0]);
      a[2 * half + 1] = gelu_half2(h[2 * j + half].r[1]);
    } else
#endif
    {
      const float2 lo = h[2 * j + half].pair(0), hi = h[2 * j + half].pair(1);
      a[2 * half] = half2_bits(gelu<A>(lo.x), gelu<A>(lo.y));
      a[2 * half + 1] = half2_bits(gelu<A>(hi.x), gelu<A>(hi.y));
    }
  }
}

template <Acc A>
__device__ __forceinline__ void gelu_to_a(const cn::Frag<A> (&h)[2 * kNP1], std::uint32_t (&a)[kK2][4]) {
#pragma unroll
  for (int j = 0; j < kK2; ++j)
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const float2 lo = h[2 * j + half].pair(0), hi = h[2 * j + half].pair(1);
      a[j][2 * half] = half2_bits(gelu<A>(lo.x), gelu<A>(lo.y));
      a[j][2 * half + 1] = half2_bits(gelu<A>(hi.x), gelu<A>(hi.y));
    }
}

// A W2 stage: O += GELU(H)[k step j] · W2.
template <Acc A>
__device__ __forceinline__ void gemm2_stage(cn::Frag<A> (&o)[kTiles], const std::uint32_t (&a)[4],
                                            const uint4* slot, int lane) {
#pragma unroll
  for (int np = 0; np < kNP2; ++np) {
    const uint4 b = slot[np * 32 + lane];
    o[2 * np].mma(a, b.x, b.y);
    o[2 * np + 1].mma(a, b.z, b.w);
  }
}

// A hidden slice: 8 stages of W1, the GELU, 4 stages of W2.
template <int Threads, Acc A>
__device__ __forceinline__ void chunk(cn::Frag<A> (&o)[kTiles], Ring& ring, int& q, std::uint32_t a_base,
                                      int lane) {
  cn::Frag<A> h[2 * kNP1];
#pragma unroll
  for (int nt = 0; nt < 2 * kNP1; ++nt) h[nt].clear();
#pragma unroll
  for (int i = 0; i < kW1Stages; ++i) {
    gemm1_stage<A>(h, a_base, acquire<Threads>(ring, q++), i, lane);
    if ((i & 1) != 0) {
#pragma unroll
      for (int nt = 0; nt < 2 * kNP1; ++nt) h[nt].promote();
    }
  }
  std::uint32_t a[kK2][4];
  gelu_to_a<A>(h, a);
#pragma unroll
  for (int j = 0; j < kK2; ++j) gemm2_stage<A>(o, a[j], acquire<Threads>(ring, q++), lane);
#pragma unroll
  for (int nt = 0; nt < kTiles; ++nt) o[nt].promote();
}

template <int Threads, bool Interleaved = false, Acc A>
__device__ __forceinline__ void paired_gemm2(cn::Frag<A> (&o)[kTiles], const cn::Frag<A> (&h)[2 * kNP1],
                                             Ring& ring, int& q, int lane) {
#pragma unroll
  for (int j = 0; j < kK2; j += 2) {
    std::uint32_t a[4];
    gelu_stage(h, j, a);
    const auto* slot = acquire_wide<Threads, Interleaved>(ring, q++);
    gemm2_stage(o, a, slot, lane);
    gelu_stage(h, j + 1, a);
    gemm2_stage(o, a, slot + kStageVec, lane);
  }
}

// Two hidden slices share each ldmatrix of X. The W1 sums stay independent and W2 always consumes the two
// slices from left to right. Its GELU frees H one K step at a time.
template <int Threads, Acc A>
__device__ __forceinline__ void chunk_pair(cn::Frag<A> (&o)[kTiles], Ring& ring, int& q, std::uint32_t a_base,
                                           int lane) {
  cn::Frag<A> h0[2 * kNP1], h1[2 * kNP1];
#pragma unroll
  for (int nt = 0; nt < 2 * kNP1; ++nt) {
    h0[nt].clear();
    h1[nt].clear();
  }
#pragma unroll
  for (int i = 0; i < kW1Stages; ++i) {
    const auto* first = acquire_wide<Threads>(ring, q++);
    InputStage a;
    load_input_stage(a, a_base, i);
    gemm1_stage(h0, a, first, lane);
    gemm1_stage(h1, a, first + kStageVec, lane);
  }
  paired_gemm2<Threads>(o, h0, ring, q, lane);
  paired_gemm2<Threads>(o, h1, ring, q, lane);
}

// In the compact tile, eight consecutive rows each take a packet in different banks.
template <bool Compact>
__device__ __forceinline__ __half* residual_at(__half* tile, int row, int channel) {
  if constexpr (Compact) return tile + row * kChannels + (channel ^ ((row & 7) * 8));
  return tile + row * kLdx + channel;
}

// LayerNorm and residual of the warp's 16 rows, in place in the x tile (shared memory), then the write of the
// whole rows. Mean, then variance of the deviations (two passes over the registers), in f32.
template <Acc A, bool Compact = false>
__device__ __forceinline__ void finish_rows(const cn::Frag<A> (&o)[kTiles], __half* s, const Params& p,
                                            long t0, int warp, int lane) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float sum = 0.F;
#pragma unroll
    for (int nt = 0; nt < kTiles; ++nt) {
      const float2 v = o[nt].pair(h);
      sum += v.x + v.y;
    }
    const float mean = quad_sum(sum) * (1.F / kChannels);
    float sq = 0.F;
#pragma unroll
    for (int nt = 0; nt < kTiles; ++nt) {
      const float2 v = o[nt].pair(h);
      sq += (v.x - mean) * (v.x - mean) + (v.y - mean) * (v.y - mean);
    }
    const float r = rsqrtf(quad_sum(sq) * (1.F / kChannels) + p.eps);
    const int row = warp * kRows + g + 8 * h;
#pragma unroll
    for (int nt = 0; nt < kTiles; ++nt) {
      const int ch = nt * 8 + 2 * t;
      const float2 v = o[nt].pair(h);
      const float2 gm = __ldg(reinterpret_cast<const float2*>(p.gamma + ch));
      const float2 bt = __ldg(reinterpret_cast<const float2*>(p.beta + ch));
      auto* at = reinterpret_cast<__half2*>(residual_at<Compact>(s, row, ch));
      const float2 x = __half22float2(*at);
      if constexpr (A == Acc::kF16) {
        // The normalization and the affine go back to Half separately before the residual.
        const float nx = half_round((v.x - mean) * r);
        const float ny = half_round((v.y - mean) * r);
        *at = cn::to_half2(x.x + half_round(fmaf(nx, gm.x, bt.x)), x.y + half_round(fmaf(ny, gm.y, bt.y)));
      } else {
        *at = cn::to_half2(x.x + ((v.x - mean) * r * gm.x + bt.x), x.y + ((v.y - mean) * r * gm.y + bt.y));
      }
    }
  }
  __syncwarp();
  constexpr int kChunks = kChannels / 8;
  for (int i = lane; i < kRows * kChunks; i += 32) {
    const int r = i / kChunks, c = i - r * kChunks;
    const long token = t0 + warp * kRows + r;
    if (token >= p.tokens) continue;
    *reinterpret_cast<uint4*>(p.out + token * kChannels + c * 8) =
        *reinterpret_cast<const uint4*>(residual_at<Compact>(s, warp * kRows + r, c * 8));
  }
}

// Share blockIdx.y of O, in f32, to partial (splits > 1).
template <Acc A>
__device__ __forceinline__ void spill_rows(const cn::Frag<A> (&o)[kTiles], const Params& p, long t0, int warp,
                                           int lane) {
  const int g = lane >> 2, t = lane & 3;
  float* base = p.partial + static_cast<long>(blockIdx.y) * p.tokens * kChannels + 2 * t;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const long token = t0 + warp * kRows + g + 8 * h;
    if (token >= p.tokens) continue;
#pragma unroll
    for (int nt = 0; nt < kTiles; ++nt)
      *reinterpret_cast<float2*>(base + token * kChannels + nt * 8) = o[nt].pair(h);
  }
}

// The output of W2 is rounded to FP16 before the LayerNorm, once all the FP32 sums are finished.
template <Acc A>
__device__ __forceinline__ void round_mlp_output(cn::Frag<A> (&o)[kTiles]) {
  if constexpr (A != Acc::kF16) {
#pragma unroll
    for (auto& tile : o) {
#pragma unroll
      for (float& value : tile.r) value = __half2float(__float2half_rn(value));
    }
  }
}

// An MLP layer over 16 · Warps tokens (blockIdx.x), for the hidden slices of share blockIdx.y.
template <int Warps, Acc A, bool Paired = false>
__global__ void __launch_bounds__(Warps * 32, Warps == 4 ? 2 : 1) mlp_kernel(Params p) {
  static_assert(Warps == 4 || Warps == 8, "64 or 128 tokens per block");
  using B = Block<Warps>;
  constexpr int kGroupsPerChunk = kChunkStages / (Paired ? 2 : 1);
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto* s = reinterpret_cast<__half*>(smem_raw);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const long t0 = static_cast<long>(blockIdx.x) * B::kTokens;
  const int chunks = p.hidden / kHiddenTile;
  const int c0 = static_cast<int>(blockIdx.y) * chunks / p.splits;
  const int c1 = (static_cast<int>(blockIdx.y) + 1) * chunks / p.splits;

  load_tokens<B::kThreads, B::kTokens>(s, p, t0);
  cp_async_commit();
  Ring ring{.w = p.w,
            .slots = reinterpret_cast<uint4*>(smem_raw + B::kTileBytes),
            .next = c0 * kGroupsPerChunk,
            .end = c1 * kGroupsPerChunk};
  if constexpr (Paired) {
    issue_wide<B::kThreads>(ring);
  } else {
    issue<B::kThreads>(ring);
    issue<B::kThreads>(ring);
  }

  const std::uint32_t a_base =
      cn::smem_u32(s) +
      static_cast<std::uint32_t>(((warp * kRows + (lane & 15)) * kLdx + (lane >> 4) * 8) * 2);
  cn::Frag<A> o[kTiles];
#pragma unroll
  for (int nt = 0; nt < kTiles; ++nt) o[nt].clear();
  int q = c0 * kGroupsPerChunk;
  if constexpr (Paired) {
#pragma unroll 1
    for (int c = c0; c < c1; c += 2) chunk_pair<B::kThreads>(o, ring, q, a_base, lane);
  } else {
#pragma unroll 1
    for (int c = c0; c < c1; ++c) chunk<B::kThreads, A>(o, ring, q, a_base, lane);
  }
  if (p.splits > 1) {
    spill_rows<A>(o, p, t0, warp, lane);
    return;
  }
  round_mlp_output(o);
  finish_rows<A>(o, s, p, t0, warp, lane);
}

// The end of a layer with a split hidden layer: one warp per token, four channels per thread. Sum of the
// shares in order, LayerNorm (two passes), residual, FP16 rounding.
__global__ void __launch_bounds__(256) finish_kernel(Params p) {
  const long token = static_cast<long>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (token >= p.tokens) return;
  const long at = token * kChannels + 4 * lane;
  float4 v = make_float4(0.F, 0.F, 0.F, 0.F);
  for (int k = 0; k < p.splits; ++k) {
    const float4 part = *reinterpret_cast<const float4*>(p.partial + k * p.tokens * kChannels + at);
    v.x += part.x, v.y += part.y, v.z += part.z, v.w += part.w;
  }
  v.x = __half2float(__float2half_rn(v.x));
  v.y = __half2float(__float2half_rn(v.y));
  v.z = __half2float(__float2half_rn(v.z));
  v.w = __half2float(__float2half_rn(v.w));
  float sum = v.x + v.y + v.z + v.w;
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) sum += __shfl_xor_sync(0xffffffffU, sum, m);
  const float mean = sum * (1.F / kChannels);
  const float dx = v.x - mean, dy = v.y - mean, dz = v.z - mean, dw = v.w - mean;
  float sq = dx * dx + dy * dy + dz * dz + dw * dw;
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) sq += __shfl_xor_sync(0xffffffffU, sq, m);
  const float r = rsqrtf(sq * (1.F / kChannels) + p.eps);
  const float4 gm = __ldg(reinterpret_cast<const float4*>(p.gamma) + lane);
  const float4 bt = __ldg(reinterpret_cast<const float4*>(p.beta) + lane);
  const uint2 xr = __ldg(reinterpret_cast<const uint2*>(p.x + at));
  const float2 x01 = cn::unpack_half2(xr.x), x23 = cn::unpack_half2(xr.y);
  uint2 w;
  w.x = half2_bits(x01.x + (dx * r * gm.x + bt.x), x01.y + (dy * r * gm.y + bt.y));
  w.y = half2_bits(x23.x + (dz * r * gm.z + bt.z), x23.y + (dw * r * gm.w + bt.w));
  *reinterpret_cast<uint2*>(p.out + at) = w;
}

}  // namespace kirari::gpu::cuda::gmflow_mlp

// --- MLP compact ---

// MLP at the quarter on Ada: each warp keeps its 16 tokens. The last layer accumulates in FP32.

namespace kirari::gpu::cuda::gmflow_mlp {

using CompactBlock = Block<6>;
inline constexpr int kCompactHidden = 1024;
inline constexpr int kChunks = kChannels / 8;
inline constexpr int kStagesPerPlane = kW1Stages / 2;
using MessageFragments = InputStage[kStagesPerPlane];

inline constexpr int kCompactSmem = CompactBlock::kTokens * kChannels * 2 + 4 * kStageVec * 16;

template <int Threads, int Rows>
__device__ __forceinline__ void load_residual(__half* s, const Params& p, long first) {
  for (int i = static_cast<int>(threadIdx.x); i < Rows * kChunks; i += Threads) {
    const int row = i / kChunks, ch = (i % kChunks) * 8;
    const bool valid = first + row < p.tokens;
    const auto* ptr = valid ? p.x + (first + row) * kChannels + ch : p.x;
    cn::cp_async16(cn::smem_u32(residual_at<true>(s, row, ch)), ptr, valid);
  }
}

__device__ __forceinline__ void residual_stage(InputStage& a, __half* s, int warp, int lane, int i) {
  const int row = warp * kRows + (lane & 15), chunk = (lane >> 4) * 8;
#pragma unroll
  for (int kl = 0; kl < 2; ++kl) {
    const int ch = (2 * i + kl) * 16 + chunk;
    cn::ldmatrix4(a[kl], cn::smem_u32(residual_at<true>(s, row, ch)));
  }
}

// Same m16n8k16 A fragment as ldmatrix, read directly then kept during the whole layer.
__device__ __forceinline__ void message_stage(InputStage& a, const Params& p, long first, int warp, int lane,
                                              int i) {
  const long row = first + warp * kRows + (lane >> 2);
  const int ch0 = i * 32 + 2 * (lane & 3);
#pragma unroll
  for (int kl = 0; kl < 2; ++kl) {
    const int ch = ch0 + 16 * kl;
#pragma unroll
    for (int hi = 0; hi < 2; ++hi) {
      const long t = row + 8 * hi;
      const auto* from = t < p.tokens ? p.message + t * kChannels + ch : p.message;
      a[kl][hi] = t < p.tokens ? __ldg(reinterpret_cast<const std::uint32_t*>(from)) : 0U;
      a[kl][2 + hi] = t < p.tokens ? __ldg(reinterpret_cast<const std::uint32_t*>(from + 8)) : 0U;
    }
  }
}

template <int Threads, Acc A>
__device__ __forceinline__ void compact_chunk(cn::Frag<A> (&o)[kTiles], Ring& ring, int& q, __half* s,
                                              int warp, int lane, const MessageFragments& cached) {
  cn::Frag<A> h0[2 * kNP1], h1[2 * kNP1];
#pragma unroll
  for (int nt = 0; nt < 2 * kNP1; ++nt) {
    h0[nt].clear();
    h1[nt].clear();
  }
#pragma unroll 1
  for (int i = 0; i < kStagesPerPlane; ++i) {
    const auto* slot = acquire_wide<Threads>(ring, q++);
    InputStage a;
    residual_stage(a, s, warp, lane, i);
    gemm1_stage(h0, a, slot, lane);
    gemm1_stage(h1, a, slot + kStageVec, lane);
  }
#pragma unroll
  for (int i = 0; i < kStagesPerPlane; ++i) {
    const auto* slot = acquire_wide<Threads>(ring, q++);
    gemm1_stage(h0, cached[i], slot, lane);
    gemm1_stage(h1, cached[i], slot + kStageVec, lane);
  }
  paired_gemm2<Threads>(o, h0, ring, q, lane);
  paired_gemm2<Threads>(o, h1, ring, q, lane);
}

// Only for 1,024 hidden channels, in one share and with FP16 sums.
__global__ void __launch_bounds__(CompactBlock::kThreads, 2) mlp_compact96(Params p) {
  using B = CompactBlock;
  constexpr int kGroupsPerChunk = kChunkStages / 2;
  constexpr int kChunks = kCompactHidden / kHiddenTile;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto* s = reinterpret_cast<__half*>(smem_raw);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const long t0 = static_cast<long>(blockIdx.x) * B::kTokens;

  load_residual<B::kThreads, B::kTokens>(s, p, t0);
  cp_async_commit();
  Ring ring{.w = p.w,
            .slots = reinterpret_cast<uint4*>(s + B::kTokens * kChannels),
            .next = 0,
            .end = kChunks * kGroupsPerChunk};
  issue_wide<B::kThreads>(ring);
  MessageFragments cached{};
#pragma unroll
  for (int i = 0; i < kStagesPerPlane; ++i) message_stage(cached[i], p, t0, warp, lane, i);
  cn::Frag<Acc::kF16> o[kTiles];
#pragma unroll
  for (auto& tile : o) tile.clear();
  int q = 0;
#pragma unroll 1
  for (int c = 0; c < kChunks; c += 2) compact_chunk<B::kThreads>(o, ring, q, s, warp, lane, cached);
  finish_rows<Acc::kF16, true>(o, s, p, t0, warp, lane);
}

using StrictFrag = cn::Frag<Acc::kF32>;
inline constexpr int kCompactStrictSmem = Block<4>::kTokens * kChannels * 2 + 4 * kStageVec * 16;

// A single hidden slice in flight. A wide slot gathers two consecutive stages of the slice.
__device__ __forceinline__ void compact_strict_chunk(StrictFrag (&o)[kTiles], Ring& ring, int& q, __half* s,
                                                     int warp, int lane, const MessageFragments& cached) {
  constexpr int kThreads = Block<4>::kThreads;
  StrictFrag h[2 * kNP1];
#pragma unroll
  for (auto& tile : h) tile.clear();
#pragma unroll 1
  for (int i = 0; i < kStagesPerPlane; i += 2) {
    const auto* slot = acquire_wide<kThreads, true>(ring, q++);
    InputStage a;
    residual_stage(a, s, warp, lane, i);
    gemm1_stage(h, a, slot, lane);
    residual_stage(a, s, warp, lane, i + 1);
    gemm1_stage(h, a, slot + kStageVec, lane);
  }
#pragma unroll
  for (int i = 0; i < kStagesPerPlane; i += 2) {
    const auto* slot = acquire_wide<kThreads, true>(ring, q++);
    gemm1_stage(h, cached[i], slot, lane);
    gemm1_stage(h, cached[i + 1], slot + kStageVec, lane);
  }
  paired_gemm2<kThreads, true>(o, h, ring, q, lane);
}

// Only Ada takes this path. The other binaries compile without constraining the registers to three CTAs.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 890
inline constexpr int kCompactStrictBlocks = 2;
#else
inline constexpr int kCompactStrictBlocks = 3;
#endif

// Strict MLP at the quarter with 1,024 hidden channels and a single share.
__global__ void __launch_bounds__(Block<4>::kThreads, kCompactStrictBlocks) mlp_compact_strict64(Params p) {
  using B = Block<4>;
  constexpr int kHiddenChunks = kCompactHidden / kHiddenTile;
  constexpr int kGroupsPerChunk = kChunkStages / 2;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto* s = reinterpret_cast<__half*>(smem_raw);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const long t0 = static_cast<long>(blockIdx.x) * B::kTokens;

  load_residual<B::kThreads, B::kTokens>(s, p, t0);
  cp_async_commit();
  Ring ring{.w = p.w,
            .slots = reinterpret_cast<uint4*>(s + B::kTokens * kChannels),
            .next = 0,
            .end = kHiddenChunks * kGroupsPerChunk};
  issue_wide<B::kThreads, true>(ring);
  MessageFragments cached{};
#pragma unroll
  for (int i = 0; i < kStagesPerPlane; ++i) message_stage(cached[i], p, t0, warp, lane, i);
  StrictFrag o[kTiles];
#pragma unroll
  for (auto& tile : o) tile.clear();
  int q = 0;
#pragma unroll 1
  for (int c = 0; c < kHiddenChunks; ++c) compact_strict_chunk(o, ring, q, s, warp, lane, cached);
  round_mlp_output(o);
  finish_rows<Acc::kF32, true>(o, s, p, t0, warp, lane);
}

}  // namespace kirari::gpu::cuda::gmflow_mlp
