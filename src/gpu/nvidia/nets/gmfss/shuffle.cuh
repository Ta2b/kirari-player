// The GridNet convolution followed by PixelShuffle(2) of native GMFSS (nets/gmfss/conv_plan.cu), written into
// the ring of the tail (nets/gmfss/grid.cuh): one tile computes two phases of a 2 × 2 output block, sharing
// the halo and the PReLU; same weights, sums and order as independent phase convolutions
// (kernels/conv/conv.cuh). Reference: the GridNet of GMFSS Fortuna Union.
#pragma once

#include "gpu/nvidia/kernels/conv/conv.cuh"

namespace kirari::gpu::cuda::gmfss_shuffle_reuse {
namespace cn = conv_native;
inline constexpr int kRingRows = 128;
constexpr int kRows = 1;    // per warp
constexpr int kPhases = 2;  // per tile
using G = cn::Geometry<3, 1, kRows>;
constexpr int kSmemBytes = G::kIR * G::kIC * (64 + 8) * sizeof(__half);  // the input tile

__device__ __forceinline__ void store_ring(const cn::Frag<cn::Acc::kF32> (&acc)[kRows * 2][8],
                                           const cn::Params& p, const float* phase_bias, int x0, int y0,
                                           int warp, int lane, int phase) {
  constexpr int kChannels = 64;
  const int pixel = lane / 4, pair = lane % 4;
  const bool odd = (pair & 1) != 0;
  const int slot = (pair >> 1) | ((pair & 1) << 1);
  float2 bias[8];
#pragma unroll
  for (int n = 0; n < 8; ++n) bias[n] = __ldg(reinterpret_cast<const float2*>(phase_bias + n * 8 + 2 * pair));
#pragma unroll
  for (int f = 0; f < kRows * 2; ++f) {
    const int y = y0 + warp * kRows + f / 2;
    if (y >= p.oh) continue;
    const long row = static_cast<long>((2 * y + (phase >> 1)) & (kRingRows - 1)) * (2 * p.ow);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int x = x0 + 16 * (f & 1) + pixel + 8 * h;
      const long offset = (row + 2L * x + (phase & 1)) * kChannels;
      // Four lanes handle a pixel. The exchange between neighbours keeps the two FP16x2 words and allows an
      // aligned store of four channels, without an output buffer.
#pragma unroll
      for (int n = 0; n < 8; n += 2) {
        const auto packed = [&](int i) {
          const float2 v = acc[f][i].pair(h);
          const __half2_raw value = cn::to_half2(v.x + bias[i].x, v.y + bias[i].y);
          return std::uint32_t{value.x} | (std::uint32_t{value.y} << 16U);
        };
        const auto lo = packed(n), hi = packed(n + 1);
        const auto neighbor = __shfl_xor_sync(0xffffffffU, odd ? lo : hi, 1, 4);
        const uint2 words = odd ? make_uint2(neighbor, hi) : make_uint2(lo, neighbor);
        if (x < p.ow) *reinterpret_cast<uint2*>(p.out + offset + n * 8 + 4 * slot) = words;
      }
    }
  }
}

// PixelShuffle(2): the halo and the optional PReLU serve several phases. The weights, biases, order of the
// sums and stores are those of the independent phases.
__device__ __forceinline__ void shuffle(cn::Params p, int first_y, __half* input) {
  constexpr int kKc = 64, kCt = 64, kSteps = kKc / 16;
  const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
  const int y0 = first_y + static_cast<int>(blockIdx.y) * G::kTH;
  const int x0 = static_cast<int>(blockIdx.x) * cn::kTW;
  const int first = static_cast<int>(blockIdx.z) * kPhases;
  cn::load_nhwc<kKc, 1, G::kIR, G::kIC>(input, p, 0, y0 - 1, x0 - 1);
  cn::cp_async_wait_all();
  __syncthreads();
  if (p.in_slope != 1.F) {
    cn::prelu_tile<kKc, G::kIR * G::kIC>(input, p.in_slope);
    __syncthreads();
  }
#pragma unroll 1
  for (int phase = first; phase < first + kPhases; ++phase) {
    cn::Frag<cn::Acc::kF32> acc[kRows * 2][kCt / 8];
#pragma unroll
    for (int f = 0; f < kRows * 2; ++f)
#pragma unroll
      for (int nt = 0; nt < kCt / 8; ++nt) acc[f][nt].clear();
    const uint4* weights = p.w + phase * 9 * kSteps * (kCt / 16) * 32;
    cn::accumulate<kKc, kCt, 3, 1, kRows, cn::Acc::kF32>(acc, input, weights, 0, kSteps, 0, 9, warp, lane);
    const float* bias = p.bias + phase * kCt;
    store_ring(acc, p, bias, x0, y0, warp, lane, phase);
  }
}

static __global__ void __launch_bounds__(cn::kThreads, 2) conv_shuffle_ring(cn::Params p, int first_y) {
  extern __shared__ __align__(16) unsigned char shared[];
  shuffle(p, first_y, reinterpret_cast<__half*>(shared));
}
}  // namespace kirari::gpu::cuda::gmfss_shuffle_reuse
