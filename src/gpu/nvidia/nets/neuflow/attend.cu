// The cross attention of the native NeuFlow (nets/neuflow/kernels.h): one head of 192 channels, each token of
// an image over all those of the other, in the manner of FlashAttention-2 as GMFlow's windows
// (nets/gmflow/window_attention.cuh). A block takes 16 queries per warp, kept in registers; the keys and the
// values come by tiles of 32 through shared memory, one tile ahead. It has four warps, or eight where the
// blocks of four would be more than the SMs and take a second round. The scores and the sums are in FP32, the
// shares in FP16.
#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/nets/neuflow/kernels.h"
#include "onnx/neuflow.h"

namespace kirari::gpu::cuda::neuflow {
namespace {

namespace cn = conv_native;
using Frag = cn::Frag<cn::Acc::kF32>;
using TileFrag = cn::Frag<cn::Acc::kF16>;

constexpr int kFew = 4, kMany = 8;  // the warps of a block
constexpr int kD = onnx::kNeuflowTokens, kProjected = 3 * kD;
constexpr int kPerWarp = 16, kKeys = 32;
constexpr int kLds = kD + 8;  // halves from a row to the next, without conflicts between banks
constexpr int kSteps = kD / 16, kEights = kD / 8;
constexpr int kTileBytes = kKeys * kLds * 2;
constexpr int kShared = 2 * 2 * kTileBytes;  // the keys then the values, for two tiles
static_assert(kMany * kPerWarp * kLds * 2 <= kShared);
constexpr float kScale = 1.4426950408889634F / 13.856406460551018F;  // 1/√192, in base 2

struct Params {
  const __half* projected;  // [2][count][query, key, value]
  __half* out;              // [2][count][192]
  int count;
};

// Asks for the rows [first, first + Rows) of a part (0: query, 1: key, 2: value) of an image; zeros past its
// end.
template <int Rows, int Warps>
__device__ __forceinline__ void ask(std::uint32_t shared, const __half* image, int count, int first,
                                    int part) {
  constexpr int kPieces = kD / 8;
  for (int i = static_cast<int>(threadIdx.x); i < Rows * kPieces; i += 32 * Warps) {
    const int row = i / kPieces, piece = i % kPieces;
    const bool ok = first + row < count;
    const __half* const from =
        image + static_cast<std::int64_t>(ok ? first + row : 0) * kProjected + part * kD + piece * 8;
    ptx::cp_async16(shared + static_cast<std::uint32_t>((row * kLds + piece * 8) * 2), from, ok);
  }
}
template <int Warps>
__device__ __forceinline__ void ask_keys(std::uint32_t shared, const __half* image, int count, int first) {
  if (first < count) {
    ask<kKeys, Warps>(shared, image, count, first, 1);
    ask<kKeys, Warps>(shared + kTileBytes, image, count, first, 2);
  }
  ptx::cp_async_commit();
}

// Two rows of queries of a lane: their largest score so far, the sum of their shares.
struct Rows {
  float peak[2] = {-INFINITY, -INFINITY};
  float total[2] = {0.F, 0.F};
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
inline constexpr bool kFp8 = true;
#else
inline constexpr bool kFp8 = false;
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
inline constexpr bool kDirectPv = true;
#else
inline constexpr bool kDirectPv = false;
#endif
constexpr float kShareScale = 64.F;

// The scores of a tile as shares of the largest so far, in the fragments of the product by the values;
// returns the per-row rescale factors `kept` to fuse into the FP32 running sums (or applies them immediately
// on sm_75 to avoid register spills).
__device__ __forceinline__ void softmax(const TileFrag (&scores)[kKeys / 8], int left, int lane, Rows& rows,
                                        Frag (&sums)[kEights], float (&kept)[2],
                                        std::uint32_t (&shares)[kFp8 ? 1 : kKeys / 16][4]) {
  const int t = lane & 3;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float x[kKeys / 4], top = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < kKeys / 8; ++nt) {
      const float2 v = scores[nt].pair(h);
      const int key = 8 * nt + 2 * t;
      x[2 * nt] = key < left ? v.x * kScale : -INFINITY;
      x[2 * nt + 1] = key + 1 < left ? v.y * kScale : -INFINITY;
      top = fmaxf(top, fmaxf(x[2 * nt], x[2 * nt + 1]));
    }
    const float peak = fmaxf(rows.peak[h], ptx::quad_max(top));
    kept[h] = rows.peak[h] == -INFINITY ? 0.F : ptx::exp2_fast(rows.peak[h] - peak);
    rows.peak[h] = peak;
    float total = 0.F;
#pragma unroll
    for (int i = 0; i < kKeys / 4; ++i) {
      x[i] = peak == -INFINITY ? 0.F : ptx::exp2_fast(x[i] - peak);
      total += x[i];
    }
    rows.total[h] = fmaf(rows.total[h], kept[h], total);
    if constexpr (kDirectPv) {
#pragma unroll
      for (int nt = 0; nt < kEights; ++nt) {
        sums[nt].r[2 * h] *= kept[h];
        sums[nt].r[2 * h + 1] *= kept[h];
      }
    }
    if constexpr (kFp8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
      shares[0][h] = ptx::cvt_f32x4_to_e4m3x4(kShareScale * x[0], kShareScale * x[1], kShareScale * x[2],
                                               kShareScale * x[3]);
      shares[0][2 + h] = ptx::cvt_f32x4_to_e4m3x4(kShareScale * x[4], kShareScale * x[5], kShareScale * x[6],
                                                   kShareScale * x[7]);
#endif
    } else {
#pragma unroll
      for (int k = 0; k < kKeys / 16; ++k) {
        shares[k][h] = ptx::half2_bits(x[4 * k], x[4 * k + 1]);
        shares[k][2 + h] = ptx::half2_bits(x[4 * k + 2], x[4 * k + 3]);
      }
    }
  }
}

template <int Warps>
__global__ void __launch_bounds__(32 * Warps, 1) attend_kernel(Params p) {
  constexpr int kQueries = Warps * kPerWarp;
  extern __shared__ __align__(16) unsigned char shared_raw[];
  const std::uint32_t shared = ptx::smem_u32(shared_raw);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int first = static_cast<int>(blockIdx.x) * kQueries, side = static_cast<int>(blockIdx.y);
  const std::int64_t image = static_cast<std::int64_t>(p.count) * kProjected;
  const __half* const others = p.projected + (side ^ 1) * image;
  ask<kQueries, Warps>(shared, p.projected + side * image, p.count, first, 0);
  ptx::cp_async_wait_all();
  __syncthreads();
  std::uint32_t query[kFp8 ? kSteps / 2 : kSteps][4];
  const std::uint32_t mine =
      shared + static_cast<std::uint32_t>(((warp * 16 + (lane & 15)) * kLds + (lane >> 4) * 8) * 2);
  if constexpr (kFp8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
    for (int k = 0; k < kSteps / 2; ++k) {
      std::uint32_t q0[4], q1[4];
      ptx::ldmatrix4(q0, mine + static_cast<std::uint32_t>((2 * k) * 32));
      ptx::ldmatrix4(q1, mine + static_cast<std::uint32_t>((2 * k + 1) * 32));
      query[k][0] = ptx::cvt_f16x2_to_e4m3x2(q0[0], q0[2]);
      query[k][1] = ptx::cvt_f16x2_to_e4m3x2(q0[1], q0[3]);
      query[k][2] = ptx::cvt_f16x2_to_e4m3x2(q1[0], q1[2]);
      query[k][3] = ptx::cvt_f16x2_to_e4m3x2(q1[1], q1[3]);
    }
#endif
  } else {
#pragma unroll
    for (int k = 0; k < kSteps; ++k) ptx::ldmatrix4(query[k], mine + static_cast<std::uint32_t>(k * 32));
  }
  __syncthreads();

  Frag sums[kEights];
#pragma unroll
  for (auto& s : sums) s.clear();
  Rows rows;
  // A row of keys for a lane: 8 · (lane / 16) + lane mod 8, channels 8 · (lane / 8 mod 2); of values,
  // transposed.
  const auto keys_at =
      static_cast<std::uint32_t>((((lane >> 4) * 8 + (lane & 7)) * kLds + (lane >> 3 & 1) * 8) * 2);
  const auto values_at =
      static_cast<std::uint32_t>((((lane >> 3 & 1) * 8 + (lane & 7)) * kLds + (lane >> 4) * 8) * 2);
  constexpr std::uint32_t kSixteen = 16 * kLds * 2;
  ask_keys<Warps>(shared, others, p.count, 0);
  for (int from = 0, turn = 0; from < p.count; from += kKeys, turn ^= 1) {
    ptx::cp_async_wait<0>();
    __syncthreads();  // the tile is there, and the one before is no longer read
    const std::uint32_t tile = shared + static_cast<std::uint32_t>(turn * 2 * kTileBytes);
    ask_keys<Warps>(shared + static_cast<std::uint32_t>((turn ^ 1) * 2 * kTileBytes), others, p.count,
                    from + kKeys);
    TileFrag scores[kKeys / 8];
#pragma unroll
    for (auto& s : scores) s.clear();
    if constexpr (kFp8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#pragma unroll
      for (int k = 0; k < kSteps / 2; ++k)
#pragma unroll
        for (int n = 0; n < kKeys / 16; ++n) {
          std::uint32_t b0[4], b1[4];
          const std::uint32_t at = tile + keys_at + static_cast<std::uint32_t>(n) * kSixteen;
          ptx::ldmatrix4(b0, at + static_cast<std::uint32_t>((2 * k) * 32));
          ptx::ldmatrix4(b1, at + static_cast<std::uint32_t>((2 * k + 1) * 32));
          ptx::mma_fp8_f16(scores[2 * n].r, query[k], ptx::cvt_f16x2_to_e4m3x2(b0[0], b0[1]),
                           ptx::cvt_f16x2_to_e4m3x2(b1[0], b1[1]));
          ptx::mma_fp8_f16(scores[2 * n + 1].r, query[k], ptx::cvt_f16x2_to_e4m3x2(b0[2], b0[3]),
                           ptx::cvt_f16x2_to_e4m3x2(b1[2], b1[3]));
        }
#endif
    } else {
#pragma unroll
      for (int k = 0; k < kSteps; ++k)
#pragma unroll
        for (int n = 0; n < kKeys / 16; ++n) {
          std::uint32_t b[4];
          ptx::ldmatrix4(b, tile + keys_at + static_cast<std::uint32_t>(n) * kSixteen +
                                static_cast<std::uint32_t>(k * 32));
          scores[2 * n].mma(query[k], b[0], b[1]);
          scores[2 * n + 1].mma(query[k], b[2], b[3]);
        }
    }
    std::uint32_t shares[kFp8 ? 1 : kKeys / 16][4];
    float kept[2];
    softmax(scores, p.count - from, lane, rows, sums, kept, shares);
    if constexpr (kDirectPv) {
#pragma unroll
      for (int k = 0; k < kKeys / 16; ++k)
#pragma unroll
        for (int n = 0; n < kSteps; ++n) {
          std::uint32_t b[4];
          ptx::ldmatrix4_trans(b, tile + kTileBytes + values_at + static_cast<std::uint32_t>(k) * kSixteen +
                                      static_cast<std::uint32_t>(n * 32));
          sums[2 * n].mma(shares[k], b[0], b[1]);
          sums[2 * n + 1].mma(shares[k], b[2], b[3]);
        }
    } else {
#pragma unroll
      for (int n = 0; n < kSteps; ++n) {
        TileFrag tile_pv[2];
        tile_pv[0].clear();
        tile_pv[1].clear();
        if constexpr (kFp8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
          std::uint32_t v0[4], v1[4];
          const std::uint32_t at = tile + kTileBytes + values_at + static_cast<std::uint32_t>(n * 32);
          ptx::ldmatrix4_trans(v0, at);
          ptx::ldmatrix4_trans(v1, at + kSixteen);
          ptx::mma_fp8_f16(tile_pv[0].r, shares[0], ptx::cvt_f16x2_to_e4m3x2(v0[0], v0[1]),
                           ptx::cvt_f16x2_to_e4m3x2(v1[0], v1[1]));
          ptx::mma_fp8_f16(tile_pv[1].r, shares[0], ptx::cvt_f16x2_to_e4m3x2(v0[2], v0[3]),
                           ptx::cvt_f16x2_to_e4m3x2(v1[2], v1[3]));
#endif
        } else {
#pragma unroll
          for (int k = 0; k < kKeys / 16; ++k) {
            std::uint32_t b[4];
            ptx::ldmatrix4_trans(b, tile + kTileBytes + values_at + static_cast<std::uint32_t>(k) * kSixteen +
                                        static_cast<std::uint32_t>(n * 32));
            tile_pv[0].mma(shares[k], b[0], b[1]);
            tile_pv[1].mma(shares[k], b[2], b[3]);
          }
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const float2 lo = tile_pv[j].pair(0), hi = tile_pv[j].pair(1);
          sums[2 * n + j].r[0] = fmaf(sums[2 * n + j].r[0], kept[0], lo.x);
          sums[2 * n + j].r[1] = fmaf(sums[2 * n + j].r[1], kept[0], lo.y);
          sums[2 * n + j].r[2] = fmaf(sums[2 * n + j].r[2], kept[1], hi.x);
          sums[2 * n + j].r[3] = fmaf(sums[2 * n + j].r[3], kept[1], hi.y);
        }
      }
    }
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const float inverse =
        (kFp8 ? (1.F / kShareScale) : 1.F) * ptx::inverse_fast(ptx::quad_sum(rows.total[h]));
    const int token = first + warp * 16 + (lane >> 2) + 8 * h;
    if (token >= p.count) continue;
    auto* const to = reinterpret_cast<__half2*>(
        p.out + (static_cast<std::int64_t>(side) * p.count + token) * kD + 2 * (lane & 3));
#pragma unroll
    for (int nt = 0; nt < kEights; ++nt) {
      const float2 v = sums[nt].pair(h);
      to[nt * 4] = ptx::to_half2(v.x * inverse, v.y * inverse);
    }
  }
}

}  // namespace

cudaError_t allow_attend() {
  const cudaError_t few = allow_shared(attend_kernel<kFew>, kShared);
  return few != cudaSuccess ? few : allow_shared(attend_kernel<kMany>, kShared);
}

cudaError_t launch_attend(cudaStream_t stream, const void* projected, Cells cells, void* out, int sms) {
  const auto blocks = [&](int warps) {
    const int queries = warps * kPerWarp;
    return (cells.count() + queries - 1) / queries;
  };
  const int warps = 2 * blocks(kFew) <= sms ? kFew : kMany;
  const dim3 grid(static_cast<unsigned>(blocks(warps)), 2);
  const Params p{static_cast<const __half*>(projected), static_cast<__half*>(out), cells.count()};
  (warps == kFew ? attend_kernel<kFew> : attend_kernel<kMany>)<<<grid, 32 * warps, kShared, stream>>>(p);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda::neuflow
