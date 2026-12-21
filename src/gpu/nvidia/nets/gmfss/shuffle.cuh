// The GridNet convolution followed by PixelShuffle(2) of native GMFSS (nets/gmfss/conv_plan.cu): one tile
// computes the four phases of a 2 × 2 output block, sharing the halo and the PReLU; same weights, sums and
// order as four independent phase convolutions (kernels/conv/conv.cuh). Reference: the GridNet of GMFSS
// Fortuna Union.
#pragma once

#include "gpu/nvidia/kernels/conv/conv.cuh"

namespace kirari::gpu::cuda::gmfss_shuffle_reuse {
namespace cn = conv_native;
inline constexpr int kRingRows = 128;

template <int Rows, bool Ring = false>
constexpr int smem_bytes() {
  using G = cn::Geometry<3, 1, Rows>;
  constexpr int in = G::kIR * G::kIC * (64 + 8) * sizeof(__half);
  constexpr int out = G::kTH * cn::kTW * (64 + 8) * sizeof(__half);
  return in + (Ring ? 0 : out);
}

template <int Rows, cn::Acc A>
__device__ __forceinline__ void store_ring(const cn::Frag<A> (&acc)[Rows * 2][8], const cn::Params& p,
                                           const float* phase_bias, int x0, int y0, int warp, int lane,
                                           int phase) {
  constexpr int kChannels = 64;
  const int pixel = lane / 4, pair = lane % 4;
  const bool odd = (pair & 1) != 0;
  const int slot = (pair >> 1) | ((pair & 1) << 1);
  float2 bias[8];
#pragma unroll
  for (int n = 0; n < 8; ++n) bias[n] = __ldg(reinterpret_cast<const float2*>(phase_bias + n * 8 + 2 * pair));
#pragma unroll
  for (int f = 0; f < Rows * 2; ++f) {
    const int y = y0 + warp * Rows + f / 2;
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
template <int Rows, int Phases, cn::Acc A, bool Ring>
__device__ __forceinline__ void shuffle(cn::Params p, int first_y, __half* input) {
  static_assert(Phases == 2 || Phases == 4);
  static_assert(!Ring || A != cn::Acc::kMixed);
  using G = cn::Geometry<3, 1, Rows>;
  constexpr int kKc = 64, kCt = 64, kSteps = kKc / 16;
  auto* output = input + G::kIR * G::kIC * (kKc + 8);
  const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
  const int y0 = first_y + static_cast<int>(blockIdx.y) * G::kTH;
  const int x0 = static_cast<int>(blockIdx.x) * cn::kTW;
  const int first = static_cast<int>(blockIdx.z) * Phases;
  cn::load_nhwc<kKc, 1, G::kIR, G::kIC>(input, p, 0, y0 - 1, x0 - 1);
  cn::cp_async_wait_all();
  __syncthreads();
  if (p.in_slope != 1.F) {
    cn::prelu_tile<kKc, G::kIR * G::kIC>(input, p.in_slope);
    __syncthreads();
  }
#pragma unroll 1
  for (int phase = first; phase < first + Phases; ++phase) {
    cn::Frag<A> acc[Rows * 2][kCt / 8];
#pragma unroll
    for (int f = 0; f < Rows * 2; ++f)
#pragma unroll
      for (int nt = 0; nt < kCt / 8; ++nt) acc[f][nt].clear();
    const uint4* weights = p.w + phase * 9 * kSteps * (kCt / 16) * 32;
    cn::accumulate<kKc, kCt, 3, 1, Rows, A, false>(acc, input, weights, 0, kSteps, 0, 9, warp, lane);
    const float* bias = p.bias + phase * kCt;
    if constexpr (Ring) {
      store_ring<Rows, A>(acc, p, bias, x0, y0, warp, lane, phase);
    } else {
      cn::stage<kCt, Rows, A>(acc, output, bias, warp, lane);
      __syncthreads();
      cn::store<kCt, Rows, cn::Out::kPhase>(output, p, y0, x0, phase, 0);
      if (phase + 1 < first + Phases) __syncthreads();  // reuse of the output buffer
    }
  }
}
template <cn::Acc A>
static __global__ void __launch_bounds__(cn::kThreads, 2) conv_shuffle_ring(cn::Params p, int first_y) {
  extern __shared__ __align__(16) unsigned char shared[];
  shuffle<1, 2, A, true>(p, first_y, reinterpret_cast<__half*>(shared));
}
}  // namespace kirari::gpu::cuda::gmfss_shuffle_reuse
