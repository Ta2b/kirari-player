// Sections : Grille : anneau de lignes ; Grille : entrée RVB ; Grille : tête ; Grille : jonctions ; Grille :
// convolutions repliées ; Grille : queue.
//
// Deux convolutions du GridNet à la suite par bandes. La première écrit chaque ligne une seule
// fois dans un anneau, et la seconde relit ses halos. Les produits et arrondis RIFE restent les mêmes.

#pragma once

#include <algorithm>
#include <array>
#include <vector>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/nets/gmfss/shuffle.cuh"
#include "gpu/nvidia/nets/rife/plan.h"
#include "prepare/gmfss_grid.h"

// --- Grille : anneau de lignes ---

namespace kirari::gpu::cuda::gmfss_grid_ring {
namespace rn = rife_native;
inline constexpr int kChannels = 64, kBandRows = 96, kRingRows = 128;
static_assert(kBandRows + 2 * rn::kWarps + 1 <= kRingRows && (kRingRows & (kRingRows - 1)) == 0);

template <int Rows>
__device__ __forceinline__ void store_ring(const __half* s, const rn::Params& p, int y, int x) {
  constexpr int tile_height = Rows * rn::kWarps;
  constexpr int chunks = kChannels / 8, ld = kChannels + 8;
  for (int i = static_cast<int>(threadIdx.x); i < tile_height * rn::kTW * chunks; i += rn::kThreads) {
    const int q = i / chunks, c = (i % chunks) * 8;
    const int yy = y + q / rn::kTW, xx = x + q % rn::kTW;
    if (yy >= p.oh || xx >= p.ow) continue;
    const uint4 v = *reinterpret_cast<const uint4*>(s + q * ld + c);
    const long pixel = static_cast<long>(yy) * p.ow + xx;
    const long ring_pixel = static_cast<long>(yy & (kRingRows - 1)) * p.ow + xx;
    *reinterpret_cast<uint4*>(p.out + ring_pixel * p.out_ld + c) = rn::finish8(v, p, pixel, c);
  }
}

template <int Rows, bool ReadRing, bool Ahead>
__global__ void __launch_bounds__(rn::kThreads, 2) conv_band(rn::Params p, int first_y) {
  extern __shared__ __align__(16) unsigned char shared[];
  auto* s = reinterpret_cast<__half*>(shared);
  constexpr int tile_height = Rows * rn::kWarps;
  constexpr int ring_mask = kRingRows - 1;
  const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
  const int y = first_y + static_cast<int>(blockIdx.y) * tile_height;
  const int x = static_cast<int>(blockIdx.x) * rn::kTW;
  constexpr auto acc_type = rn::Acc::kF16;
  rn::Frag<acc_type> acc[Rows * 2][kChannels / 8];
  if constexpr (ReadRing) {
    using G = rn::Geometry<3, 1, Rows>;
    const auto base = rn::smem_u32(s);
    constexpr int chunk = kChannels / 8, stride = kChannels + 8;
    for (int j = static_cast<int>(threadIdx.x); j < G::kIR * G::kIC * chunk; j += rn::kThreads) {
      const int q = j / chunk, c = 8 * (j % chunk);
      const int sy = y + q / G::kIC - 1, sx = x + q % G::kIC - 1;
      const bool ok = sy >= 0 && sy < p.ih && sx >= 0 && sx < p.iw;
      const long at = static_cast<long>(sy & ring_mask) * p.iw + sx;
      const auto* from = ok ? p.in + at * p.in_ld + c : p.in;
      rn::cp_async16(base + static_cast<std::uint32_t>((q * stride + c) * 2), from, ok);
    }
    rn::cp_async_wait_all();
    __syncthreads();
#pragma unroll
    for (int f = 0; f < Rows * 2; ++f)
#pragma unroll
      for (int n = 0; n < kChannels / 8; ++n) acc[f][n].clear();
    rn::accumulate<kChannels, kChannels, 3, 1, Rows, acc_type, Ahead>(acc, s, p.w, 0, 4, 0, 9, warp, lane);
  } else {
    rn::conv_sums<kChannels, kChannels, 3, 1, Rows, rn::In::kNhwc, acc_type, Ahead>(acc, s, p, y, x, 0, 0,
                                                                                    warp, lane);
  }
  __syncthreads();
  rn::stage<kChannels, Rows, acc_type>(acc, s, p.bias, warp, lane);
  __syncthreads();
  if constexpr (!ReadRing) {
    store_ring<Rows>(s, p, y, x);
  } else {
    rn::store<kChannels, Rows, rn::Out::kNhwc>(s, p, y, x, 0, 0);
  }
}

using Band = void (*)(rn::Params, int, int, cudaStream_t);

template <int Rows, bool ReadRing, bool Ahead>
void enqueue_band(rn::Params p, int first, int last, cudaStream_t stream) {
  constexpr int tile = Rows * rn::kWarps;
  constexpr int smem = rn::smem_bytes(kChannels, kChannels, 3, 1, Rows);
  const dim3 grid((p.ow + rn::kTW - 1) / rn::kTW, (last - first + tile - 1) / tile, 1);
  p.oh = last;
  conv_band<Rows, ReadRing, Ahead><<<grid, rn::kThreads, smem, stream>>>(p, first);
}

template <bool ReadRing>
Band pick_band(int rows, bool ahead) {
  if (rows == 1) return ahead ? enqueue_band<1, ReadRing, true> : enqueue_band<1, ReadRing, false>;
  return ahead ? enqueue_band<2, ReadRing, true> : enqueue_band<2, ReadRing, false>;
}

// Le lecteur garde les deux tranches K32 et la prélecture choisies par le régleur.
template <int Rows, bool Ahead>
__global__ void __launch_bounds__(rn::kThreads, 2) read_k32(rn::Params p, int first_y) {
  extern __shared__ __align__(16) unsigned char memory[];
  auto* shared = reinterpret_cast<__half*>(memory);
  constexpr auto acc = rn::Acc::kF16;
  const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
  const int y = first_y + static_cast<int>(blockIdx.y) * (rn::kWarps * Rows);
  const int x = static_cast<int>(blockIdx.x) * rn::kTW;
  rn::Frag<acc> sums[Rows * 2][kChannels / 8];
  rn::conv_sums<32, kChannels, 3, 1, Rows, rn::In::kNhwc, acc, Ahead, kRingRows>(sums, shared, p, y, x, 0, 0,
                                                                                 warp, lane);
  __syncthreads();
  rn::stage<kChannels, Rows, acc>(sums, shared, p.bias, warp, lane);
  __syncthreads();
  rn::store<kChannels, Rows, rn::Out::kNhwc>(shared, p, y, x, 0, 0);
}

template <int Rows, bool Ahead>
void read_k32_band(rn::Params p, int first, int last, cudaStream_t stream) {
  constexpr int rows = Rows * rn::kWarps;
  constexpr int bytes = rn::smem_bytes(32, kChannels, 3, 1, Rows);
  const dim3 grid((p.ow + rn::kTW - 1) / rn::kTW, (last - first + rows - 1) / rows);
  p.oh = last;
  read_k32<Rows, Ahead><<<grid, rn::kThreads, bytes, stream>>>(p, first);
}

inline Band pick_exact(int kc, int ct, int rows, bool ahead) {
  if (ct != kChannels || (rows != 1 && rows != 2)) return nullptr;
  if (kc == kChannels) return pick_band<true>(rows, ahead);
  if (kc != 32) return nullptr;
  if (rows == 1) return ahead ? read_k32_band<1, true> : read_k32_band<1, false>;
  return ahead ? read_k32_band<2, true> : read_k32_band<2, false>;
}

template <class Producer>
inline void enqueue_bands(rn::Params first, rn::Params second, int first_rows, const Producer& produce,
                          Band consume, cudaStream_t stream, int band_rows = kBandRows) {
  const int tile = first_rows * rn::kWarps;
  int produced = 0;
  for (int y = 0; y < second.oh; y += band_rows) {
    const int end = std::min(y + band_rows, second.oh);
    // Le noyau suivant lit jusqu'à la ligne end. La tuile entière qui la contient est produite une fois.
    const int need = std::min(first.oh, (end + tile) / tile * tile);
    if (need > produced) produce(first, produced, need, stream);
    consume(second, y, end, stream);
    produced = need;
  }
}

inline void enqueue_residual(rn::Params first, rn::Params second, int first_rows, bool first_ahead,
                             int second_rows, bool second_ahead, cudaStream_t stream) {
  enqueue_bands(first, second, first_rows, pick_band<false>(first_rows, first_ahead),
                pick_band<true>(second_rows, second_ahead), stream);
}
}  // namespace kirari::gpu::cuda::gmfss_grid_ring

// --- Grille : entrée RVB ---

namespace kirari::gpu::cuda::gmfss_grid_rgb {
namespace rn = rife_native;

__device__ __forceinline__ __half clamp_half(__half x) {
  return __float2half(fminf(fmaxf(__half2float(x), 0.F), 1.F));
}

template <int Kc, int Rows, rn::Acc A>
__device__ __forceinline__ void ring_sums(rn::Frag<A> (&acc)[Rows * 2][2], __half* input, rn::Params p,
                                          int y0, int x0, int warp, int lane) {
  using G = rn::Geometry<3, 1, Rows>;
  constexpr int chunks = Kc / 8, ld = Kc + 8;
  constexpr int mask = gmfss_shuffle_reuse::kRingRows - 1;
#pragma unroll
  for (int f = 0; f < Rows * 2; ++f)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) acc[f][nt].clear();
#pragma unroll 1
  for (int q = 0; q < 64 / Kc; ++q) {
    if (q > 0) __syncthreads();
    const auto base = rn::smem_u32(input);
    for (int i = static_cast<int>(threadIdx.x); i < G::kIR * G::kIC * chunks; i += rn::kThreads) {
      const int pixel = i / chunks, c = (i % chunks) * 8;
      const int y = y0 - 1 + pixel / G::kIC, x = x0 - 1 + pixel % G::kIC;
      const bool ok = y >= 0 && y < p.ih && x >= 0 && x < p.iw;
      const long at = static_cast<long>(y & mask) * p.iw + x;
      const __half* ptr = ok ? p.in + at * p.in_ld + q * Kc + c : p.in;
      rn::cp_async16(base + static_cast<std::uint32_t>((pixel * ld + c) * 2), ptr, ok);
    }
    rn::cp_async_wait_all();
    __syncthreads();
    rn::accumulate<Kc, 16, 3, 1, Rows, A>(acc, input, p.w, q, 4, 0, 9, warp, lane);
  }
}

// Conv_last 64→3. Le paquet CT=16 reste commun, mais le second fragment ne
// contribue pas à l'image. La somme et l'arrondi précédant la saturation
// suivent les mêmes instructions que pour conv_kernel puis unpack_image.
template <int Kc, int Rows, rn::Acc A, bool Ring>
__device__ __forceinline__ void rgb(rn::Params p, int first_y, int last_y, __half* input) {
  const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
  const int y0 = first_y + static_cast<int>(blockIdx.y) * rn::kWarps * Rows;
  const int x0 = static_cast<int>(blockIdx.x) * rn::kTW;
  rn::Frag<A> acc[Rows * 2][2];
  if constexpr (Ring)
    ring_sums<Kc, Rows, A>(acc, input, p, y0, x0, warp, lane);
  else
    rn::conv_sums<Kc, 16, 3, 1, Rows, rn::In::kNhwc, A, false>(acc, input, p, y0, x0, 0, 0, warp, lane);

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
      const auto rounded = rn::to_half2(v.x + b0, v.y + b1);
      const long i = static_cast<long>(y) * p.ow + px;
      p.out[channel * plane + i] = clamp_half(__low2half(rounded));
      if (channel == 0) p.out[plane + i] = clamp_half(__high2half(rounded));
    }
  }
}

template <int Kc, int Rows, rn::Acc A>
__global__ void __launch_bounds__(rn::kThreads, 2) conv_rgb(rn::Params p) {
  extern __shared__ __align__(16) unsigned char shared[];
  rgb<Kc, Rows, A, false>(p, 0, p.oh, reinterpret_cast<__half*>(shared));
}

template <int Kc, rn::Acc A = rn::Acc::kF32>
__global__ void __launch_bounds__(rn::kThreads, 2) conv_rgb_ring(rn::Params p, int first_y, int last_y) {
  extern __shared__ __align__(16) unsigned char shared[];
  rgb<Kc, 2, A, true>(p, first_y, last_y, reinterpret_cast<__half*>(shared));
}
}  // namespace kirari::gpu::cuda::gmfss_grid_rgb

// --- Grille : tête ---

namespace kirari::gpu::cuda::gmfss_grid_head {
namespace rn = rife_native;
struct Images {
  const __half* a;
  const __half* middle;
  const __half* b;
};
using Launch = void (*)(dim3, int, cudaStream_t, const rn::Params&, Images);

__device__ __forceinline__ std::uint32_t activated_pair(__half lo, __half hi, float slope) {
  __half2 pair = __halves2half2(lo, hi);
  if (slope != 1.F) {
    const float2 values = __half22float2(pair);
    pair = __floats2half2_rn(values.x < 0.F ? values.x * slope : values.x,
                             values.y < 0.F ? values.y * slope : values.y);
  }
  return static_cast<std::uint32_t>(__half_as_ushort(__low2half(pair))) |
         (static_cast<std::uint32_t>(__half_as_ushort(__high2half(pair))) << 16U);
}

// Les neuf plans entrent dans la même tuile de 16 canaux que le chemin pack_head, PReLU inclus.
// Le poids rangé, l'ordre des MMA et l'épilogue sont ceux de la convolution ordinaire.
template <int CT, int Rows, rn::Acc A, bool WriteRing = false>
__global__ void __launch_bounds__(rn::kThreads, 2) conv_planes(rn::Params p, Images images, int first_y) {
  static_assert(!WriteRing || (CT == gmfss_grid_ring::kChannels && A == rn::Acc::kF16));
  constexpr int kInput = 16, kPad = kInput + 8;
  using G = rn::Geometry<3, 1, Rows>;
  extern __shared__ __align__(16) unsigned char bytes[];
  auto* shared = reinterpret_cast<__half*>(bytes);
  const int top = (WriteRing ? first_y : 0) + static_cast<int>(blockIdx.y) * G::kTH;
  const int left = static_cast<int>(blockIdx.x) * rn::kTW;
  const long plane = static_cast<long>(p.iw) * p.ih;
  const __half zero = __ushort_as_half(0);
  for (int i = static_cast<int>(threadIdx.x); i < G::kIR * G::kIC; i += rn::kThreads) {
    const int y = top + i / G::kIC - 1;
    const int x = left + i % G::kIC - 1;
    auto* out = reinterpret_cast<uint4*>(shared + i * kPad);
    if (y < 0 || y >= p.ih || x < 0 || x >= p.iw) {
      out[0] = out[1] = make_uint4(0, 0, 0, 0);
      continue;
    }
    const long at = static_cast<long>(y) * p.iw + x;
    const auto* a = images.a + at;
    const auto* mid = images.middle + at;
    const auto* b = images.b + at;
    const float slope = p.in_slope;
    out[0] =
        make_uint4(activated_pair(a[0], a[plane], slope), activated_pair(a[2 * plane], mid[0], slope),
                   activated_pair(mid[plane], mid[2 * plane], slope), activated_pair(b[0], b[plane], slope));
    out[1] = make_uint4(activated_pair(b[2 * plane], zero, slope), 0, 0, 0);
  }
  __syncthreads();
  const int z = static_cast<int>(blockIdx.z);
  const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
  constexpr int weight_stride = 9 * (CT / 16) * 32;
  rn::Frag<A> sums[Rows * 2][CT / 8];
#pragma unroll
  for (int f = 0; f < Rows * 2; ++f)
#pragma unroll
    for (int n = 0; n < CT / 8; ++n) sums[f][n].clear();
  rn::accumulate<kInput, CT, 3, 1, Rows, A>(sums, shared, p.w + z * weight_stride, 0, 1, 0, 9, warp, lane);
  __syncthreads();
  rn::stage<CT, Rows, A>(sums, shared, p.bias + z * CT, warp, lane);
  __syncthreads();
  if constexpr (WriteRing)
    gmfss_grid_ring::store_ring<Rows>(shared, p, top, left);
  else
    rn::store<CT, Rows, rn::Out::kNhwc>(shared, p, top, left, 0, z * CT);
}

template <int CT, int Rows, rn::Acc A>
void launch(dim3 grid, int bytes, cudaStream_t stream, const rn::Params& p, Images images) {
  conv_planes<CT, Rows, A><<<grid, rn::kThreads, bytes, stream>>>(p, images, 0);
}

template <int Rows>
void enqueue_ring(rn::Params first, rn::Params second, Images images, gmfss_grid_ring::Band consume,
                  cudaStream_t stream, int band_rows) {
  const auto produce = [images](rn::Params p, int y, int end, cudaStream_t s) {
    constexpr int CT = gmfss_grid_ring::kChannels;
    constexpr int tile = rn::kWarps * Rows;
    constexpr int bytes = rn::smem_bytes(16, CT, 3, 1, Rows);
    const dim3 grid((p.ow + rn::kTW - 1) / rn::kTW, (end - y + tile - 1) / tile);
    p.oh = end;
    conv_planes<CT, Rows, rn::Acc::kF16, true><<<grid, rn::kThreads, bytes, s>>>(p, images, y);
  };
  gmfss_grid_ring::enqueue_bands(first, second, Rows, produce, consume, stream, band_rows);
}

inline void enqueue_ring(rn::Params first, rn::Params second, Images images, const rn::Config& config,
                         gmfss_grid_ring::Band consume, cudaStream_t stream,
                         int band_rows = gmfss_grid_ring::kBandRows) {
  if (config.rows == 2) return enqueue_ring<2>(first, second, images, consume, stream, band_rows);
  enqueue_ring<1>(first, second, images, consume, stream, band_rows);
}

inline Launch pick(const rn::Config& config, RifeNativeSums sums) {
  if (config.kc != 16 || config.ksplit != 1 || config.ahead || config.bands != 0) return nullptr;
  if (sums == RifeNativeSums::kF16) {
    if (config.ct == 32 && config.rows == 1) return launch<32, 1, rn::Acc::kF16>;
    if (config.ct == 64 && config.rows == 1) return launch<64, 1, rn::Acc::kF16>;
    if (config.ct == 64 && config.rows == 2) return launch<64, 2, rn::Acc::kF16>;
  }
  if (sums == RifeNativeSums::kF32 && config.ct == 32 && config.rows == 2)
    return launch<32, 2, rn::Acc::kF32>;
  return nullptr;
}

}  // namespace kirari::gpu::cuda::gmfss_grid_head

// --- Grille : jonctions ---

namespace kirari::gpu::cuda::gmfss_grid_join {
namespace rn = rife_native;
inline constexpr int kChannels = gmfss_grid_ring::kChannels;
inline constexpr int kBandRows = gmfss_grid_ring::kBandRows, kRingRows = gmfss_grid_ring::kRingRows;
inline constexpr int kWorkspaceRows = 3 * kRingRows;
inline constexpr int kRingMask = kRingRows - 1;
static_assert(kBandRows % 16 == 0 && kBandRows + 17 <= kRingRows);

template <int Kc, int Rows, bool Ahead>
__device__ __forceinline__ void sums_ring(rn::Frag<rn::Acc::kF16> (&acc)[Rows * 2][8], __half* s,
                                          const rn::Params& p, int y, int x, int warp, int lane) {
  using G = rn::Geometry<3, 1, Rows>;
  constexpr int kChunks = Kc / 8, kStride = Kc + 8;
  const auto base = rn::smem_u32(s);
#pragma unroll
  for (int f = 0; f < Rows * 2; ++f)
#pragma unroll
    for (int n = 0; n < kChannels / 8; ++n) acc[f][n].clear();

  // Même ordre que conv_sums : toutes les prises de la première tranche, puis celles de la suivante.
  // Chaque tranche remplace la précédente dans le halo, après la dernière lecture par les MMA.
#pragma unroll 1
  for (int slice = 0; slice < kChannels / Kc; ++slice) {
    if (slice != 0) __syncthreads();
    for (int j = static_cast<int>(threadIdx.x); j < G::kIR * G::kIC * kChunks; j += rn::kThreads) {
      const int q = j / kChunks, c = 8 * (j % kChunks);
      const int row = y + q / G::kIC - 1, col = x + q % G::kIC - 1;
      const bool valid = row >= 0 && row < p.ih && col >= 0 && col < p.iw;
      const long at = static_cast<long>(row & kRingMask) * p.iw + col;
      const auto* from = valid ? p.in + at * p.in_ld + slice * Kc + c : p.in;
      rn::cp_async16(base + static_cast<std::uint32_t>((q * kStride + c) * 2), from, valid);
    }
    rn::cp_async_wait_all();
    __syncthreads();
    if (p.in_slope != 1.F) {
      rn::prelu_tile<Kc, G::kIR * G::kIC>(s, p.in_slope);
      __syncthreads();
    }
    rn::accumulate<Kc, kChannels, 3, 1, Rows, rn::Acc::kF16, Ahead>(acc, s, p.w, slice, kChannels / 16, 0, 9,
                                                                    warp, lane);
  }
}

template <int Rows>
__device__ __forceinline__ void store_phase(const __half* s, const rn::Params& p, int y, int x, int z) {
  constexpr int kChunks = kChannels / 8, kStride = kChannels + 8;
  for (int i = static_cast<int>(threadIdx.x); i < Rows * rn::kWarps * rn::kTW * kChunks; i += rn::kThreads) {
    const int q = i / kChunks, c = (i % kChunks) * 8;
    const int yy = y + q / rn::kTW, xx = x + q % rn::kTW;
    if (yy >= p.oh || xx >= p.ow) continue;
    const long row = (2 * yy + (z >> 1)) & kRingMask;
    const long pixel = row * (2 * p.ow) + 2 * xx + (z & 1);
    const __half* from = s + q * kStride + c;
    auto* out = reinterpret_cast<uint4*>(p.out + pixel * p.out_ld + c);
    *out = *reinterpret_cast<const uint4*>(from);
  }
}

template <int Kc, int Rows>
__device__ __forceinline__ void sums_up_pair(rn::Frag<rn::Acc::kF16> (&acc)[2][Rows * 2][8], __half* s,
                                             const rn::Params& p, int y, int x, int first_phase, int warp,
                                             int lane) {
  constexpr int kWidth = rn::kTW + 2, kRows = Rows * rn::kWarps + 1, kStride = Kc + 8;
  const int kcs = p.cin / 16;
#pragma unroll
  for (int px = 0; px < 2; ++px)
#pragma unroll
    for (int f = 0; f < Rows * 2; ++f)
#pragma unroll
      for (int n = 0; n < kChannels / 8; ++n) acc[px][f][n].clear();
#pragma unroll 1
  for (int slice = 0; slice < p.cin / Kc; ++slice) {
    if (slice != 0) __syncthreads();
    rn::load_nhwc<Kc, 1, kRows, kWidth>(s, p, slice * Kc, y + (first_phase >> 1) - 1, x - 1);
    rn::cp_async_wait_all();
    __syncthreads();
    if (p.in_slope != 1.F) {
      rn::prelu_tile<Kc, kRows * kWidth>(s, p.in_slope);
      __syncthreads();
    }
#pragma unroll
    for (int px = 0; px < 2; ++px) {
      const auto* weights = p.w + (first_phase + px) * 4 * kcs * (kChannels / 16) * 32;
      rn::accumulate<Kc, kChannels, 2, 1, Rows, rn::Acc::kF16, false, kWidth>(
          acc[px], s + px * kStride, weights, slice, kcs, 0, 4, warp, lane);
    }
  }
}

// Deux phases horizontales lisent la même tuile, à une colonne de distance. Chacune somme ses produits
// dans le même ordre qu'un bloc de la transposée ordinaire, sans partager ses accumulateurs avec l'autre.
template <int Kc, int Rows>
__global__ void __launch_bounds__(rn::kThreads, 2) up_pair(rn::Params p, int first_y) {
  extern __shared__ __align__(16) unsigned char bytes[];
  auto* s = reinterpret_cast<__half*>(bytes);
  const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
  const int y = first_y + static_cast<int>(blockIdx.y) * Rows * rn::kWarps;
  const int x = static_cast<int>(blockIdx.x) * rn::kTW;
  const int first = 2 * static_cast<int>(blockIdx.z);
  rn::Frag<rn::Acc::kF16> acc[2][Rows * 2][kChannels / 8];
  sums_up_pair<Kc, Rows>(acc, s, p, y, x, first, warp, lane);
  // Réutilisation du partagé après la dernière lecture de l'entrée, puis entre les deux écritures.
#pragma unroll
  for (int px = 0; px < 2; ++px) {
    const int z = first + px;
    __syncthreads();
    rn::stage<kChannels, Rows, rn::Acc::kF16>(acc[px], s, p.bias + z * kChannels, warp, lane);
    __syncthreads();
    store_phase<Rows>(s, p, y, x, z);
  }
}

template <int Kc, int Rows, bool Phase, bool SkipRing, bool Ahead = false>
__global__ void __launch_bounds__(rn::kThreads, 2) conv_band(rn::Params p, int first_y) {
  static_assert(!Phase || (!SkipRing && !Ahead));
  static_assert(Kc == 32 || Kc == 64);
  extern __shared__ __align__(16) unsigned char bytes[];
  auto* s = reinterpret_cast<__half*>(bytes);
  constexpr auto kAcc = rn::Acc::kF16;
  constexpr int kRows = rn::kWarps * Rows, kChunks = 8, kStride = kChannels + 8;
  const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
  const int y = first_y + static_cast<int>(blockIdx.y) * kRows;
  const int x = static_cast<int>(blockIdx.x) * rn::kTW;
  const int z = static_cast<int>(blockIdx.z);
  rn::Frag<kAcc> acc[Rows * 2][kChunks];
  if constexpr (Phase) {
    rn::conv_sums<Kc, kChannels, 2, 1, Rows, rn::In::kNhwc, kAcc, false>(acc, s, p, y, x, z, 0, warp, lane);
  } else {
    sums_ring<Kc, Rows, Ahead>(acc, s, p, y, x, warp, lane);
  }
  __syncthreads();
  rn::stage<kChannels, Rows, kAcc>(acc, s, p.bias + static_cast<long>(z) * kChannels, warp, lane);
  __syncthreads();

  if constexpr (Phase) {
    store_phase<Rows>(s, p, y, x, z);
  } else {
    for (int i = static_cast<int>(threadIdx.x); i < kRows * rn::kTW * kChunks; i += rn::kThreads) {
      const int q = i / kChunks, c = (i % kChunks) * 8;
      const int yy = y + q / rn::kTW, xx = x + q % rn::kTW;
      if (yy >= p.oh || xx >= p.ow) continue;
      const uint4 v = *reinterpret_cast<const uint4*>(s + q * kStride + c);
      const long dst = static_cast<long>(SkipRing ? yy : yy & kRingMask) * p.ow + xx;
      const long skip = static_cast<long>(SkipRing ? yy & kRingMask : yy) * p.ow + xx;
      *reinterpret_cast<uint4*>(p.out + dst * p.out_ld + c) = rn::finish8(v, p, skip, c);
    }
  }
}

template <int Kc, int Rows, bool Phase, bool SkipRing, bool Ahead = false>
void launch_band(rn::Params p, int first, int last, cudaStream_t stream) {
  constexpr int kTile = Rows * rn::kWarps;
  constexpr int kSmem = rn::smem_bytes(Kc, kChannels, Phase ? 2 : 3, 1, Rows);
  const dim3 grid((p.ow + rn::kTW - 1) / rn::kTW, (last - first + kTile - 1) / kTile, Phase ? 4 : 1);
  p.oh = last;
  conv_band<Kc, Rows, Phase, SkipRing, Ahead><<<grid, rn::kThreads, kSmem, stream>>>(p, first);
}

struct Join {
  rn::Params residual_first, residual_second, up_first, up_second;
};

struct Config {
  bool residual_ahead;
  int residual_k, up_k, up_rows;
  bool add_ahead;
  bool share_phases;
};

template <int Kc, int Rows>
void launch_up_pair(rn::Params p, int first, int last, cudaStream_t stream) {
  constexpr int kTile = Rows * rn::kWarps;
  constexpr int kInput = (kTile + 1) * (rn::kTW + 2) * (Kc + 8);
  constexpr int kOutput = kTile * rn::kTW * (kChannels + 8);
  constexpr int kSmem = 2 * std::max(kInput, kOutput);
  static_assert(kSmem <= 48 * 1024);
  const dim3 grid((p.ow + rn::kTW - 1) / rn::kTW, (last - first + kTile - 1) / kTile, 2);
  p.oh = last;
  up_pair<Kc, Rows><<<grid, rn::kThreads, kSmem, stream>>>(p, first);
}

template <int Kc, int Rows>
inline auto up_shape(bool share) {
  return share ? launch_up_pair<Kc, Rows> : launch_band<Kc, Rows, true, false>;
}

inline gmfss_grid_ring::Band up_band(const Config& cfg) {
  if (cfg.up_k == 32)
    return cfg.up_rows == 1 ? up_shape<32, 1>(cfg.share_phases) : up_shape<32, 2>(cfg.share_phases);
  return cfg.up_rows == 1 ? up_shape<64, 1>(cfg.share_phases) : up_shape<64, 2>(cfg.share_phases);
}

inline constexpr int prefix(int rows, int tile, int end) {
  return std::min((rows + tile - 1) / tile * tile, end);
}

// Les quatre convolutions gardent des coordonnées logiques globales et n'écrivent chaque ligne qu'une fois.
// Les appels du même stream ordonnent les deux producteurs avant la lecture de leur bande.
inline void join(const Join& p, const Config& cfg, cudaStream_t stream) {
  constexpr int kResTile = 2 * rn::kWarps;
  const int up_tile = cfg.up_rows * rn::kWarps;
  const int height = p.up_second.oh;
  const auto transpose = up_band(cfg);
  const auto produce = gmfss_grid_ring::pick_band<false>(2, cfg.residual_ahead);
  const auto residual =
      cfg.residual_k == 32 ? launch_band<32, 1, false, false> : launch_band<64, 1, false, false>;
  const auto add = cfg.add_ahead ? launch_band<64, 2, false, true, true> : launch_band<64, 2, false, true>;
  int res_written = 0, up_written = 0;
  for (int start = 0; start < height; start += kBandRows) {
    const int end = std::min(start + kBandRows, height);
    const int res_need = prefix(end + 1, kResTile, height);
    const int up_need = prefix((end + 2) / 2, up_tile, p.up_first.oh);
    if (up_need > up_written) transpose(p.up_first, up_written, up_need, stream);
    if (res_need > res_written) produce(p.residual_first, res_written, res_need, stream);
    residual(p.residual_second, start, end, stream);
    add(p.up_second, start, end, stream);
    res_written = res_need;
    up_written = up_need;
  }
}

}  // namespace kirari::gpu::cuda::gmfss_grid_join

// --- Grille : convolutions repliées ---

// Les deux dernières convolutions du GridNet sont linéaires. Après PixelShuffle(2), chaque phase RGB
// se calcule directement par une convolution 4 × 4 au niveau 0. On supprime l'arrondi intermédiaire
// en FP16 et on range le filtre combiné en FP16. La somme des produits reste en FP32. Les quatre bords
// prennent des filtres distincts au bord de l'image haute résolution, avec leurs biais propres.
// Les deux phases horizontales partagent une empreinte de 4 × 5 : leurs six sorties RGB occupent
// six colonnes d'un seul fragment MMA. Chaque sortie retrouve ses 16 prises dans le même ordre.

namespace kirari::gpu::cuda::gmfss_grid_folded {
namespace rn = rife_native;

constexpr int kC = 64, kTaps = 16, kSteps = 4;
constexpr int kChannels = 3, kPhases = 4, kBorders = 4;
constexpr int kChannelSlice = 32, kPhasePair = 2, kRowsPerWarp = 2;
constexpr int kInteriorCols = 5, kInteriorTaps = 4 * kInteriorCols;
constexpr int kInteriorOutputs = kPhasePair * kChannels;
constexpr int kWeightPhase = kInteriorTaps * kSteps * 32;

// Les poids des deux convolutions proviennent du même ONNX que le plan de repli. Les sommes de la
// composition se font en FP64 avant le rangement des fragments B du MMA m16n8k16, puis en FP32
// pour les bords. Le zéro au-delà du PixelShuffle exclut aussi le biais de la première convolution.
struct Packed {
  std::vector<uint2> interior;
  std::vector<float> edges;
  std::array<float, kPhases * kBorders * kChannels> bias{};
};

inline Packed pack(const prepare::GmfssGridConv& up, const prepare::GmfssGridConv& rgb) {
  const auto row = [](int phase, int border, int channel) {
    return (phase * kBorders + border) * kChannels + channel;
  };
  const auto input = [](int out, int tap, int in) { return (out * 9 + tap) * kC + in; };
  std::vector<double> combined(kPhases * kBorders * kChannels * kTaps * kC, 0.);
  Packed result;
  for (int phase = 0; phase < kPhases; ++phase) {
    const int py = phase / 2, px = phase % 2;
    for (int border = 0; border < kBorders; ++border) {
      for (int c = 0; c < kChannels; ++c) {
        const auto at = row(phase, border, c);
        double bias = rgb.bias[c];
        for (int dy = -1; dy <= 1; ++dy) {
          if ((border & 1) != 0 && dy == 2 * py - 1) continue;
          const int y = py + dy + 2;
          for (int dx = -1; dx <= 1; ++dx) {
            if ((border & 2) != 0 && dx == 2 * px - 1) continue;
            const int x = px + dx + 2, subphase = 2 * (y % 2) + x % 2;
            const int tap = (dy + 1) * 3 + dx + 1;
            for (int feature = 0; feature < kC; ++feature) {
              const int shuffled = feature * kPhases + subphase;
              const double gain = rgb.weights[input(c, tap, feature)];
              bias += gain * up.bias[shuffled];
              for (int ky = 0; ky < 3; ++ky) {
                for (int kx = 0; kx < 3; ++kx) {
                  const int out_tap = (y / 2 + ky - py) * 4 + x / 2 + kx - px;
                  double* target = combined.data() + (at * kTaps + out_tap) * kC;
                  const float* source = up.weights.data() + input(shuffled, ky * 3 + kx, 0);
                  for (int ch = 0; ch < kC; ++ch) target[ch] += gain * source[ch];
                }
              }
            }
          }
        }
        result.bias[at] = static_cast<float>(bias);
      }
    }
  }
  result.edges.assign(combined.begin(), combined.end());
  result.interior.reserve((kPhases / kPhasePair) * kWeightPhase);
  for (int py = 0; py < kPhases / kPhasePair; ++py) {
    for (int tap = 0; tap < kInteriorTaps; ++tap) {
      for (int step = 0; step < kSteps; ++step) {
        for (int lane = 0; lane < 32; ++lane) {
          const int out = lane / 4, first = step * 16 + 2 * (lane % 4);
          const auto half_bits = [&](int channel) {
            const int px = out / kChannels;
            const int x = tap % kInteriorCols - px;
            if (out >= kInteriorOutputs || x < 0 || x >= 4) return 0U;
            const int rgb_channel = out % kChannels;
            const int at = row(py * kPhasePair + px, 0, rgb_channel);
            const int own_tap = (tap / kInteriorCols) * 4 + x;
            const double v = combined[(at * kTaps + own_tap) * kC + channel];
            return static_cast<unsigned>(__half_as_ushort(__float2half_rn(static_cast<float>(v))));
          };
          result.interior.push_back(make_uint2(half_bits(first) | (half_bits(first + 1) << 16),
                                               half_bits(first + 8) | (half_bits(first + 9) << 16)));
        }
      }
    }
  }
  return result;
}

struct Params {
  const __half* input;
  __half* output;
  const uint2* weights;
  const float* bias;
  const float* edges;
  int height, width;
};

__global__ void __launch_bounds__(rn::kThreads, 2) conv(Params p) {
  constexpr int tile_rows = rn::kWarps * kRowsPerWarp, load_rows = tile_rows + 3;
  constexpr int load_cols = rn::kTW + 4, pitch = kChannelSlice + 8;
  constexpr int fragments = 2 * kRowsPerWarp, kSub = kChannelSlice / 16;
  constexpr auto precision = rn::Acc::kF32;
  extern __shared__ __align__(16) unsigned char bytes[];
  auto* storage = reinterpret_cast<__half*>(bytes);
  const int thread = static_cast<int>(threadIdx.x), warp = thread / 32, lane = thread % 32;
  // Les deux phases verticales du même pavé sont voisines dans la grille et partagent les lectures L2.
  const int bx = static_cast<int>(blockIdx.x);
  const int x0 = (bx / 2) * rn::kTW, y0 = static_cast<int>(blockIdx.y) * tile_rows;
  const int py = bx % 2;
  const rn::Params source{.in = p.input, .in_ld = kC, .ih = p.height, .iw = p.width};
  rn::Frag<precision> acc[fragments];
#pragma unroll
  for (int f = 0; f < fragments; ++f) acc[f].clear();

  const auto base =
      rn::smem_u32(storage) + static_cast<unsigned>(((lane & 15) * pitch + (lane >> 4) * 8) * 2);
#pragma unroll 1
  for (int slice = 0; slice < kC / kChannelSlice; ++slice) {
    if (slice != 0) __syncthreads();
    rn::load_nhwc<kChannelSlice, 1, load_rows, load_cols>(storage, source, slice * kChannelSlice, y0 - 2 + py,
                                                          x0 - 2);
    rn::cp_async_wait_all();
    __syncthreads();
    const uint2* w = p.weights + py * kWeightPhase + slice * kSub * 32 + lane;
#pragma unroll 1
    for (int tap = 0; tap < kInteriorTaps; ++tap) {
      const int dy = tap / kInteriorCols, dx = tap % kInteriorCols;
#pragma unroll
      for (int sub = 0; sub < kSub; ++sub) {
        const int weight_at = (tap * kSteps + sub) * 32;
        const uint2 weight = __ldg(w + weight_at);
#pragma unroll
        for (int f = 0; f < fragments; ++f) {
          const int row = warp * kRowsPerWarp + f / 2 + dy, col = 16 * (f & 1) + dx;
          const auto addr = base + static_cast<unsigned>(((row * load_cols + col) * pitch + sub * 16) * 2);
          std::uint32_t a[4];
          rn::ldmatrix4(a, addr);
          acc[f].mma(a, weight.x, weight.y);
        }
      }
    }
  }
  const int o = 2 * (lane & 3);
  if (o >= kInteriorOutputs) return;
  const int px0 = o / kChannels, px1 = (o + 1) / kChannels;
  const int c0 = o % kChannels, c1 = (o + 1) % kChannels;
  const float bias0 = __ldg(p.bias + (py * kPhasePair + px0) * kBorders * kChannels + c0);
  const float bias1 = __ldg(p.bias + (py * kPhasePair + px1) * kBorders * kChannels + c1);
  const int full_width = 2 * p.width;
  const long out_plane = static_cast<long>(2 * p.height) * full_width;
#pragma unroll
  for (int f = 0; f < fragments; ++f) {
    const int y = y0 + warp * kRowsPerWarp + f / 2, x_base = x0 + 16 * (f & 1) + (lane >> 2);
    if (y >= p.height) continue;
    const long out_row = static_cast<long>(2 * y + py) * full_width;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int x = x_base + 8 * h;
      if (x >= p.width) continue;
      const long at = out_row + 2 * x;
      const float2 v = acc[f].pair(h);
      p.output[c0 * out_plane + at + px0] = gmfss_grid_rgb::clamp_half(__float2half_rn(v.x + bias0));
      p.output[c1 * out_plane + at + px1] = gmfss_grid_rgb::clamp_half(__float2half_rn(v.y + bias1));
    }
  }
}

// L'intérieur résulte de la composition sans couper la première convolution aux bords.
// Ici les échantillons au-delà de l'image haute résolution ont déjà été exclus des coefficients.
__global__ void edges(Params p) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int point = static_cast<int>(blockIdx.x) * 4 + static_cast<int>(threadIdx.x) / 32;
  const int w = 2 * p.width, h = 2 * p.height;
  if (point >= 2 * w + 2 * (h - 2)) return;
  const bool horizontal = point < 2 * w;
  const int x = horizontal ? point % w : ((point - 2 * w) & 1) * (w - 1);
  const int y = horizontal ? (point / w) * (h - 1) : (point - 2 * w) / 2 + 1;
  const int py = y & 1, px = x & 1, phase = 2 * py + px;
  const int border = (y == 0 || y + 1 == h ? 1 : 0) | (x == 0 || x + 1 == w ? 2 : 0);
  float acc[3]{};
#pragma unroll 1
  for (int tap = 0; tap < kTaps; ++tap) {
    const int yy = y / 2 + tap / 4 - 2 + py, xx = x / 2 + tap % 4 - 2 + px;
    if (yy < 0 || yy >= p.height || xx < 0 || xx >= p.width) continue;
    const auto* a = p.input + (static_cast<long>(yy) * p.width + xx) * kC;
    const auto* b = p.edges + ((phase * kBorders + border) * kChannels * kTaps + tap) * kC;
    const float a0 = __half2float(a[lane]), a1 = __half2float(a[lane + 32]);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const auto* weight = b + c * kTaps * kC;
      acc[c] = fmaf(a0, weight[lane], acc[c]);
      acc[c] = fmaf(a1, weight[lane + 32], acc[c]);
    }
  }
#pragma unroll
  for (int step = 16; step > 0; step /= 2)
#pragma unroll
    for (int c = 0; c < 3; ++c) acc[c] += __shfl_down_sync(0xffffffffU, acc[c], step);
  if (lane == 0) {
    const long plane = static_cast<long>(h) * w, at = static_cast<long>(y) * w + x;
#pragma unroll
    for (int c = 0; c < 3; ++c)
      p.output[c * plane + at] = gmfss_grid_rgb::clamp_half(
          __float2half_rn(acc[c] + p.bias[(phase * kBorders + border) * kChannels + c]));
  }
}

inline void enqueue(const Params& p, cudaStream_t stream) {
  constexpr int tile_rows = rn::kWarps * kRowsPerWarp;
  constexpr int smem = (tile_rows + 3) * (rn::kTW + 4) * (kChannelSlice + 8) * 2;
  static_assert(smem <= 48 * 1024);
  const int cols = (p.width + rn::kTW - 1) / rn::kTW;
  const dim3 grid(2 * cols, (p.height + tile_rows - 1) / tile_rows);
  conv<<<grid, rn::kThreads, smem, stream>>>(p);
  const int boundary = 4 * p.width + 4 * p.height - 4;
  edges<<<(boundary + 3) / 4, 128, 0, stream>>>(p);
}
}  // namespace kirari::gpu::cuda::gmfss_grid_folded

// --- Grille : queue ---

namespace kirari::gpu::cuda::gmfss_grid_tail {
namespace rn = rife_native;
inline constexpr int kBandRows = 96;
inline constexpr int kInputTile = rn::kWarps, kOutputTile = 2 * rn::kWarps;
inline constexpr int kRingRows = gmfss_shuffle_reuse::kRingRows;
static_assert(kBandRows % kOutputTile == 0 && kBandRows + kOutputTile + 1 <= kRingRows);
static_assert((kRingRows & (kRingRows - 1)) == 0);

// Chaque pixel de PixelShuffle est écrit une fois. La dernière convolution lit jusqu'à la
// première ligne de la bande suivante, conservée dans l'anneau avec le halo du haut.
template <int Kc, rn::Acc Shuffle = rn::Acc::kF16>
void enqueue(rn::Params first, const rn::Params& last, cudaStream_t stream, bool sum_f32 = true) {
  constexpr int shared_a = gmfss_shuffle_reuse::smem_bytes<1, true>();
  constexpr int shared_b = rn::smem_bytes(Kc, 16, 3, 1, 2);
  const auto groups = [](int n, int tile) { return static_cast<unsigned>((n + tile - 1) / tile); };
  const int height = first.oh;
  int produced = 0;
  for (int y = 0; y < last.oh; y += kBandRows) {
    const int end = std::min(y + kBandRows, last.oh);
    const int need = std::min(height, (end + kOutputTile) / kOutputTile * kInputTile);
    if (need > produced) {
      first.oh = need;
      const dim3 blocks(groups(first.ow, rn::kTW), groups(need - produced, kInputTile), 2);
      gmfss_shuffle_reuse::conv_shuffle_ring<Shuffle>
          <<<blocks, rn::kThreads, shared_a, stream>>>(first, produced);
      produced = need;
    }
    const dim3 blocks(groups(last.ow, rn::kTW), groups(end - y, kOutputTile));
    if (sum_f32)
      gmfss_grid_rgb::conv_rgb_ring<Kc><<<blocks, rn::kThreads, shared_b, stream>>>(last, y, end);
    else
      gmfss_grid_rgb::conv_rgb_ring<Kc, rn::Acc::kF16>
          <<<blocks, rn::kThreads, shared_b, stream>>>(last, y, end);
  }
}
}  // namespace kirari::gpu::cuda::gmfss_grid_tail
