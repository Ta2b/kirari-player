// Sections : Grille : entrée RVB ; Grille : queue.
//
// La fin du GridNet de GMFSS : conv_last (64 → 3) écrite directement en trois plans, et la queue, la
// convolution du PixelShuffle et conv_last à la suite par bandes. La première écrit chaque ligne une seule
// fois dans un anneau, et la seconde relit ses halos. Les produits et arrondis RIFE restent les mêmes.

#pragma once

#include <algorithm>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/nets/gmfss/shuffle.cuh"

// --- Grille : entrée RVB ---

namespace kirari::gpu::cuda::gmfss_grid_rgb {
namespace cn = conv_native;

__device__ __forceinline__ __half clamp_half(__half x) {
  return __float2half(fminf(fmaxf(__half2float(x), 0.F), 1.F));
}

template <int Kc, int Rows, cn::Acc A>
__device__ __forceinline__ void ring_sums(cn::Frag<A> (&acc)[Rows * 2][2], __half* input, cn::Params p,
                                          int y0, int x0, int warp, int lane) {
  using G = cn::Geometry<3, 1, Rows>;
  constexpr int chunks = Kc / 8, ld = Kc + 8;
  constexpr int mask = gmfss_shuffle_reuse::kRingRows - 1;
#pragma unroll
  for (int f = 0; f < Rows * 2; ++f)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) acc[f][nt].clear();
#pragma unroll 1
  for (int q = 0; q < 64 / Kc; ++q) {
    if (q > 0) __syncthreads();
    const auto base = cn::smem_u32(input);
    for (int i = static_cast<int>(threadIdx.x); i < G::kIR * G::kIC * chunks; i += cn::kThreads) {
      const int pixel = i / chunks, c = (i % chunks) * 8;
      const int y = y0 - 1 + pixel / G::kIC, x = x0 - 1 + pixel % G::kIC;
      const bool ok = y >= 0 && y < p.ih && x >= 0 && x < p.iw;
      const long at = static_cast<long>(y & mask) * p.iw + x;
      const __half* ptr = ok ? p.in + at * p.in_ld + q * Kc + c : p.in;
      cn::cp_async16(base + static_cast<std::uint32_t>((pixel * ld + c) * 2), ptr, ok);
    }
    cn::cp_async_wait_all();
    __syncthreads();
    cn::accumulate<Kc, 16, 3, 1, Rows, A>(acc, input, p.w, q, 4, 0, 9, warp, lane);
  }
}

// Conv_last 64→3. Le paquet CT=16 reste commun, mais le second fragment ne
// contribue pas à l'image. La somme et l'arrondi précédant la saturation
// suivent les mêmes instructions que pour conv_kernel puis unpack_image.
template <int Kc, int Rows, cn::Acc A, bool Ring>
__device__ __forceinline__ void rgb(cn::Params p, int first_y, int last_y, __half* input) {
  const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
  const int y0 = first_y + static_cast<int>(blockIdx.y) * cn::kWarps * Rows;
  const int x0 = static_cast<int>(blockIdx.x) * cn::kTW;
  cn::Frag<A> acc[Rows * 2][2];
  if constexpr (Ring)
    ring_sums<Kc, Rows, A>(acc, input, p, y0, x0, warp, lane);
  else
    cn::conv_sums<Kc, 16, 3, 1, Rows, cn::In::kNhwc, A, false>(acc, input, p, y0, x0, 0, 0, warp, lane);

  const int channel = 2 * (lane % 4);
  if (channel >= 3) return;
  const float b0 = __ldg(p.bias + channel);
  const float b1 = channel == 0 ? __ldg(p.bias + 1) : 0.F;
  const long plane = static_cast<long>(p.oh) * p.ow;
#pragma unroll
  for (int f = 0; f < Rows * 2; ++f) {
    const int y = y0 + warp * Rows + f / 2;
    const int x = x0 + 16 * (f % 2) + lane / 4;
    if (y >= last_y) continue;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int px = x + 8 * h;
      if (px >= p.ow) continue;
      const float2 v = acc[f][0].pair(h);
      const auto rounded = cn::to_half2(v.x + b0, v.y + b1);
      const long i = static_cast<long>(y) * p.ow + px;
      p.out[channel * plane + i] = clamp_half(__low2half(rounded));
      if (channel == 0) p.out[plane + i] = clamp_half(__high2half(rounded));
    }
  }
}

template <int Kc, int Rows, cn::Acc A>
__global__ void __launch_bounds__(cn::kThreads, 2) conv_rgb(cn::Params p) {
  extern __shared__ __align__(16) unsigned char shared[];
  rgb<Kc, Rows, A, false>(p, 0, p.oh, reinterpret_cast<__half*>(shared));
}

template <int Kc, cn::Acc A = cn::Acc::kF32>
__global__ void __launch_bounds__(cn::kThreads, 2) conv_rgb_ring(cn::Params p, int first_y, int last_y) {
  extern __shared__ __align__(16) unsigned char shared[];
  rgb<Kc, 2, A, true>(p, first_y, last_y, reinterpret_cast<__half*>(shared));
}
}  // namespace kirari::gpu::cuda::gmfss_grid_rgb

// --- Grille : queue ---

namespace kirari::gpu::cuda::gmfss_grid_tail {
namespace cn = conv_native;
inline constexpr int kBandRows = 96;
inline constexpr int kInputTile = cn::kWarps, kOutputTile = 2 * cn::kWarps;
inline constexpr int kRingRows = gmfss_shuffle_reuse::kRingRows;
static_assert(kBandRows % kOutputTile == 0 && kBandRows + kOutputTile + 1 <= kRingRows);
static_assert((kRingRows & (kRingRows - 1)) == 0);

// Chaque pixel de PixelShuffle est écrit une fois. La dernière convolution lit jusqu'à la
// première ligne de la bande suivante, conservée dans l'anneau avec le halo du haut.
template <int Kc, cn::Acc Shuffle = cn::Acc::kF16>
void enqueue(cn::Params first, const cn::Params& last, cudaStream_t stream, bool sum_f32 = true) {
  constexpr int shared_a = gmfss_shuffle_reuse::smem_bytes<1, true>();
  constexpr int shared_b = cn::smem_bytes(Kc, 16, 3, 1, 2);
  const auto groups = [](int n, int tile) { return static_cast<unsigned>((n + tile - 1) / tile); };
  const int height = first.oh;
  int produced = 0;
  for (int y = 0; y < last.oh; y += kBandRows) {
    const int end = std::min(y + kBandRows, last.oh);
    const int need = std::min(height, (end + kOutputTile) / kOutputTile * kInputTile);
    if (need > produced) {
      first.oh = need;
      const dim3 blocks(groups(first.ow, cn::kTW), groups(need - produced, kInputTile), 2);
      gmfss_shuffle_reuse::conv_shuffle_ring<Shuffle>
          <<<blocks, cn::kThreads, shared_a, stream>>>(first, produced);
      produced = need;
    }
    const dim3 blocks(groups(last.ow, cn::kTW), groups(end - y, kOutputTile));
    if (sum_f32)
      gmfss_grid_rgb::conv_rgb_ring<Kc><<<blocks, cn::kThreads, shared_b, stream>>>(last, y, end);
    else
      gmfss_grid_rgb::conv_rgb_ring<Kc, cn::Acc::kF16>
          <<<blocks, cn::kThreads, shared_b, stream>>>(last, y, end);
  }
}
}  // namespace kirari::gpu::cuda::gmfss_grid_tail
