// Sections : Grille : anneau de lignes ; Grille : entrée RVB ; Grille : tête ; Grille : jonctions ; Grille :
// queue.
//
// Deux convolutions du GridNet à la suite par bandes. La première écrit chaque ligne une seule
// fois dans un anneau, et la seconde relit ses halos. Les produits et arrondis RIFE restent les mêmes.

#pragma once

#include <algorithm>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/nets/gmfss/shuffle.cuh"
#include "gpu/nvidia/nets/rife/plan.h"

// --- Grille : anneau de lignes ---

namespace kirari::gpu::cuda::gmfss_grid_ring {
namespace cn = conv_native;
inline constexpr int kChannels = 64, kBandRows = 96, kRingRows = 128;
static_assert(kBandRows + 2 * cn::kWarps + 1 <= kRingRows && (kRingRows & (kRingRows - 1)) == 0);

template <int Rows>
__device__ __forceinline__ void store_ring(const __half* s, const cn::Params& p, int y, int x) {
  constexpr int tile_height = Rows * cn::kWarps;
  constexpr int chunks = kChannels / 8, ld = kChannels + 8;
  for (int i = static_cast<int>(threadIdx.x); i < tile_height * cn::kTW * chunks; i += cn::kThreads) {
    const int q = i / chunks, c = (i % chunks) * 8;
    const int yy = y + q / cn::kTW, xx = x + q % cn::kTW;
    if (yy >= p.oh || xx >= p.ow) continue;
    const uint4 v = *reinterpret_cast<const uint4*>(s + q * ld + c);
    const long pixel = static_cast<long>(yy) * p.ow + xx;
    const long ring_pixel = static_cast<long>(yy & (kRingRows - 1)) * p.ow + xx;
    *reinterpret_cast<uint4*>(p.out + ring_pixel * p.out_ld + c) = cn::finish8(v, p, pixel, c);
  }
}

template <int Rows, bool ReadRing, bool Ahead>
__global__ void __launch_bounds__(cn::kThreads, 2) conv_band(cn::Params p, int first_y) {
  extern __shared__ __align__(16) unsigned char shared[];
  auto* s = reinterpret_cast<__half*>(shared);
  constexpr int tile_height = Rows * cn::kWarps;
  constexpr int ring_mask = kRingRows - 1;
  const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
  const int y = first_y + static_cast<int>(blockIdx.y) * tile_height;
  const int x = static_cast<int>(blockIdx.x) * cn::kTW;
  constexpr auto acc_type = cn::Acc::kF16;
  cn::Frag<acc_type> acc[Rows * 2][kChannels / 8];
  if constexpr (ReadRing) {
    using G = cn::Geometry<3, 1, Rows>;
    const auto base = cn::smem_u32(s);
    constexpr int chunk = kChannels / 8, stride = kChannels + 8;
    for (int j = static_cast<int>(threadIdx.x); j < G::kIR * G::kIC * chunk; j += cn::kThreads) {
      const int q = j / chunk, c = 8 * (j % chunk);
      const int sy = y + q / G::kIC - 1, sx = x + q % G::kIC - 1;
      const bool ok = sy >= 0 && sy < p.ih && sx >= 0 && sx < p.iw;
      const long at = static_cast<long>(sy & ring_mask) * p.iw + sx;
      const auto* from = ok ? p.in + at * p.in_ld + c : p.in;
      cn::cp_async16(base + static_cast<std::uint32_t>((q * stride + c) * 2), from, ok);
    }
    cn::cp_async_wait_all();
    __syncthreads();
#pragma unroll
    for (int f = 0; f < Rows * 2; ++f)
#pragma unroll
      for (int n = 0; n < kChannels / 8; ++n) acc[f][n].clear();
    cn::accumulate<kChannels, kChannels, 3, 1, Rows, acc_type, Ahead>(acc, s, p.w, 0, 4, 0, 9, warp, lane);
  } else {
    cn::conv_sums<kChannels, kChannels, 3, 1, Rows, cn::In::kNhwc, acc_type, Ahead>(acc, s, p, y, x, 0, 0,
                                                                                    warp, lane);
  }
  __syncthreads();
  cn::stage<kChannels, Rows, acc_type>(acc, s, p.bias, warp, lane);
  __syncthreads();
  if constexpr (!ReadRing) {
    store_ring<Rows>(s, p, y, x);
  } else {
    cn::store<kChannels, Rows, cn::Out::kNhwc>(s, p, y, x, 0, 0);
  }
}

using Band = void (*)(cn::Params, int, int, cudaStream_t);

template <int Rows, bool ReadRing, bool Ahead>
void enqueue_band(cn::Params p, int first, int last, cudaStream_t stream) {
  constexpr int tile = Rows * cn::kWarps;
  constexpr int smem = cn::smem_bytes(kChannels, kChannels, 3, 1, Rows);
  const dim3 grid((p.ow + cn::kTW - 1) / cn::kTW, (last - first + tile - 1) / tile, 1);
  p.oh = last;
  conv_band<Rows, ReadRing, Ahead><<<grid, cn::kThreads, smem, stream>>>(p, first);
}

template <bool ReadRing>
Band pick_band(int rows, bool ahead) {
  if (rows == 1) return ahead ? enqueue_band<1, ReadRing, true> : enqueue_band<1, ReadRing, false>;
  return ahead ? enqueue_band<2, ReadRing, true> : enqueue_band<2, ReadRing, false>;
}

// Le lecteur garde la tranche (K16 ou K32) et la prélecture choisies par le régleur : mêmes sommes dans le
// même ordre que la forme directe, seule la source change (l'anneau au lieu de la sortie entière).
template <int Kc, int Rows, bool Ahead>
__global__ void __launch_bounds__(cn::kThreads, 2) read_ring(cn::Params p, int first_y) {
  extern __shared__ __align__(16) unsigned char memory[];
  auto* shared = reinterpret_cast<__half*>(memory);
  constexpr auto acc = cn::Acc::kF16;
  const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
  const int y = first_y + static_cast<int>(blockIdx.y) * (cn::kWarps * Rows);
  const int x = static_cast<int>(blockIdx.x) * cn::kTW;
  cn::Frag<acc> sums[Rows * 2][kChannels / 8];
  cn::conv_sums<Kc, kChannels, 3, 1, Rows, cn::In::kNhwc, acc, Ahead, kRingRows>(sums, shared, p, y, x, 0, 0,
                                                                                 warp, lane);
  __syncthreads();
  cn::stage<kChannels, Rows, acc>(sums, shared, p.bias, warp, lane);
  __syncthreads();
  cn::store<kChannels, Rows, cn::Out::kNhwc>(shared, p, y, x, 0, 0);
}

template <int Kc, int Rows, bool Ahead>
void read_ring_band(cn::Params p, int first, int last, cudaStream_t stream) {
  constexpr int rows = Rows * cn::kWarps;
  constexpr int bytes = cn::smem_bytes(Kc, kChannels, 3, 1, Rows);
  const dim3 grid((p.ow + cn::kTW - 1) / cn::kTW, (last - first + rows - 1) / rows);
  p.oh = last;
  read_ring<Kc, Rows, Ahead><<<grid, cn::kThreads, bytes, stream>>>(p, first);
}

template <int Kc>
Band pick_read(int rows, bool ahead) {
  if (rows == 1) return ahead ? read_ring_band<Kc, 1, true> : read_ring_band<Kc, 1, false>;
  return ahead ? read_ring_band<Kc, 2, true> : read_ring_band<Kc, 2, false>;
}

inline Band pick_exact(int kc, int ct, int rows, bool ahead) {
  if (ct != kChannels || (rows != 1 && rows != 2)) return nullptr;
  if (kc == kChannels) return pick_band<true>(rows, ahead);
  if (kc == 32) return pick_read<32>(rows, ahead);
  if (kc == 16) return pick_read<16>(rows, ahead);
  return nullptr;
}

template <class Producer>
inline void enqueue_bands(cn::Params first, cn::Params second, int first_rows, const Producer& produce,
                          Band consume, cudaStream_t stream, int band_rows = kBandRows) {
  const int tile = first_rows * cn::kWarps;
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
}  // namespace kirari::gpu::cuda::gmfss_grid_ring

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

// --- Grille : tête ---

namespace kirari::gpu::cuda::gmfss_grid_head {
namespace cn = conv_native;
struct Images {
  const __half* a;
  const __half* middle;
  const __half* b;
};
using Launch = void (*)(dim3, int, cudaStream_t, const cn::Params&, Images);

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
template <int CT, int Rows, cn::Acc A, bool WriteRing = false>
__global__ void __launch_bounds__(cn::kThreads, 2) conv_planes(cn::Params p, Images images, int first_y) {
  static_assert(!WriteRing || (CT == gmfss_grid_ring::kChannels && A == cn::Acc::kF16));
  constexpr int kInput = 16, kPad = kInput + 8;
  using G = cn::Geometry<3, 1, Rows>;
  extern __shared__ __align__(16) unsigned char bytes[];
  auto* shared = reinterpret_cast<__half*>(bytes);
  const int top = (WriteRing ? first_y : 0) + static_cast<int>(blockIdx.y) * G::kTH;
  const int left = static_cast<int>(blockIdx.x) * cn::kTW;
  const long plane = static_cast<long>(p.iw) * p.ih;
  const __half zero = __ushort_as_half(0);
  for (int i = static_cast<int>(threadIdx.x); i < G::kIR * G::kIC; i += cn::kThreads) {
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
  cn::Frag<A> sums[Rows * 2][CT / 8];
#pragma unroll
  for (int f = 0; f < Rows * 2; ++f)
#pragma unroll
    for (int n = 0; n < CT / 8; ++n) sums[f][n].clear();
  cn::accumulate<kInput, CT, 3, 1, Rows, A>(sums, shared, p.w + z * weight_stride, 0, 1, 0, 9, warp, lane);
  __syncthreads();
  cn::stage<CT, Rows, A>(sums, shared, p.bias + z * CT, warp, lane);
  __syncthreads();
  if constexpr (WriteRing)
    gmfss_grid_ring::store_ring<Rows>(shared, p, top, left);
  else
    cn::store<CT, Rows, cn::Out::kNhwc>(shared, p, top, left, 0, z * CT);
}

template <int CT, int Rows, cn::Acc A>
void launch(dim3 grid, int bytes, cudaStream_t stream, const cn::Params& p, Images images) {
  conv_planes<CT, Rows, A><<<grid, cn::kThreads, bytes, stream>>>(p, images, 0);
}

template <int Rows>
void enqueue_ring(cn::Params first, cn::Params second, Images images, gmfss_grid_ring::Band consume,
                  cudaStream_t stream, int band_rows) {
  const auto produce = [images](cn::Params p, int y, int end, cudaStream_t s) {
    constexpr int CT = gmfss_grid_ring::kChannels;
    constexpr int tile = cn::kWarps * Rows;
    constexpr int bytes = cn::smem_bytes(16, CT, 3, 1, Rows);
    const dim3 grid((p.ow + cn::kTW - 1) / cn::kTW, (end - y + tile - 1) / tile);
    p.oh = end;
    conv_planes<CT, Rows, cn::Acc::kF16, true><<<grid, cn::kThreads, bytes, s>>>(p, images, y);
  };
  gmfss_grid_ring::enqueue_bands(first, second, Rows, produce, consume, stream, band_rows);
}

inline void enqueue_ring(cn::Params first, cn::Params second, Images images, const cn::Config& config,
                         gmfss_grid_ring::Band consume, cudaStream_t stream,
                         int band_rows = gmfss_grid_ring::kBandRows) {
  if (config.rows == 2) return enqueue_ring<2>(first, second, images, consume, stream, band_rows);
  enqueue_ring<1>(first, second, images, consume, stream, band_rows);
}

inline Launch pick(const cn::Config& config, ConvSums sums) {
  if (config.kc != 16 || config.ksplit != 1 || config.ahead || config.bands != 0) return nullptr;
  if (sums == ConvSums::kF16) {
    if (config.ct == 32 && config.rows == 1) return launch<32, 1, cn::Acc::kF16>;
    if (config.ct == 64 && config.rows == 1) return launch<64, 1, cn::Acc::kF16>;
    if (config.ct == 64 && config.rows == 2) return launch<64, 2, cn::Acc::kF16>;
  }
  if (sums == ConvSums::kF32 && config.ct == 32 && config.rows == 2) return launch<32, 2, cn::Acc::kF32>;
  return nullptr;
}

}  // namespace kirari::gpu::cuda::gmfss_grid_head

// --- Grille : jonctions ---

namespace kirari::gpu::cuda::gmfss_grid_join {
namespace cn = conv_native;
inline constexpr int kChannels = gmfss_grid_ring::kChannels;
inline constexpr int kBandRows = gmfss_grid_ring::kBandRows, kRingRows = gmfss_grid_ring::kRingRows;
inline constexpr int kWorkspaceRows = 3 * kRingRows;
inline constexpr int kRingMask = kRingRows - 1;
static_assert(kBandRows % 16 == 0 && kBandRows + 17 <= kRingRows);

template <int Kc, int Rows, bool Ahead>
__device__ __forceinline__ void sums_ring(cn::Frag<cn::Acc::kF16> (&acc)[Rows * 2][8], __half* s,
                                          const cn::Params& p, int y, int x, int warp, int lane) {
  using G = cn::Geometry<3, 1, Rows>;
  constexpr int kChunks = Kc / 8, kStride = Kc + 8;
  const auto base = cn::smem_u32(s);
#pragma unroll
  for (int f = 0; f < Rows * 2; ++f)
#pragma unroll
    for (int n = 0; n < kChannels / 8; ++n) acc[f][n].clear();

  // Même ordre que conv_sums : toutes les prises de la première tranche, puis celles de la suivante.
  // Chaque tranche remplace la précédente dans le halo, après la dernière lecture par les MMA.
#pragma unroll 1
  for (int slice = 0; slice < kChannels / Kc; ++slice) {
    if (slice != 0) __syncthreads();
    for (int j = static_cast<int>(threadIdx.x); j < G::kIR * G::kIC * kChunks; j += cn::kThreads) {
      const int q = j / kChunks, c = 8 * (j % kChunks);
      const int row = y + q / G::kIC - 1, col = x + q % G::kIC - 1;
      const bool valid = row >= 0 && row < p.ih && col >= 0 && col < p.iw;
      const long at = static_cast<long>(row & kRingMask) * p.iw + col;
      const auto* from = valid ? p.in + at * p.in_ld + slice * Kc + c : p.in;
      cn::cp_async16(base + static_cast<std::uint32_t>((q * kStride + c) * 2), from, valid);
    }
    cn::cp_async_wait_all();
    __syncthreads();
    if (p.in_slope != 1.F) {
      cn::prelu_tile<Kc, G::kIR * G::kIC>(s, p.in_slope);
      __syncthreads();
    }
    cn::accumulate<Kc, kChannels, 3, 1, Rows, cn::Acc::kF16, Ahead>(acc, s, p.w, slice, kChannels / 16, 0, 9,
                                                                    warp, lane);
  }
}

template <int Rows>
__device__ __forceinline__ void store_phase(const __half* s, const cn::Params& p, int y, int x, int z) {
  constexpr int kChunks = kChannels / 8, kStride = kChannels + 8;
  for (int i = static_cast<int>(threadIdx.x); i < Rows * cn::kWarps * cn::kTW * kChunks; i += cn::kThreads) {
    const int q = i / kChunks, c = (i % kChunks) * 8;
    const int yy = y + q / cn::kTW, xx = x + q % cn::kTW;
    if (yy >= p.oh || xx >= p.ow) continue;
    const long row = (2 * yy + (z >> 1)) & kRingMask;
    const long pixel = row * (2 * p.ow) + 2 * xx + (z & 1);
    const __half* from = s + q * kStride + c;
    auto* out = reinterpret_cast<uint4*>(p.out + pixel * p.out_ld + c);
    *out = *reinterpret_cast<const uint4*>(from);
  }
}

template <int Kc, int Rows>
__device__ __forceinline__ void sums_up_pair(cn::Frag<cn::Acc::kF16> (&acc)[2][Rows * 2][8], __half* s,
                                             const cn::Params& p, int y, int x, int first_phase, int warp,
                                             int lane) {
  constexpr int kWidth = cn::kTW + 2, kRows = Rows * cn::kWarps + 1, kStride = Kc + 8;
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
    cn::load_nhwc<Kc, 1, kRows, kWidth>(s, p, slice * Kc, y + (first_phase >> 1) - 1, x - 1);
    cn::cp_async_wait_all();
    __syncthreads();
    if (p.in_slope != 1.F) {
      cn::prelu_tile<Kc, kRows * kWidth>(s, p.in_slope);
      __syncthreads();
    }
#pragma unroll
    for (int px = 0; px < 2; ++px) {
      const auto* weights = p.w + (first_phase + px) * 4 * kcs * (kChannels / 16) * 32;
      cn::accumulate<Kc, kChannels, 2, 1, Rows, cn::Acc::kF16, false, kWidth>(
          acc[px], s + px * kStride, weights, slice, kcs, 0, 4, warp, lane);
    }
  }
}

// Deux phases horizontales lisent la même tuile, à une colonne de distance. Chacune somme ses produits
// dans le même ordre qu'un bloc de la transposée ordinaire, sans partager ses accumulateurs avec l'autre.
template <int Kc, int Rows>
__global__ void __launch_bounds__(cn::kThreads, 2) up_pair(cn::Params p, int first_y) {
  extern __shared__ __align__(16) unsigned char bytes[];
  auto* s = reinterpret_cast<__half*>(bytes);
  const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
  const int y = first_y + static_cast<int>(blockIdx.y) * Rows * cn::kWarps;
  const int x = static_cast<int>(blockIdx.x) * cn::kTW;
  const int first = 2 * static_cast<int>(blockIdx.z);
  cn::Frag<cn::Acc::kF16> acc[2][Rows * 2][kChannels / 8];
  sums_up_pair<Kc, Rows>(acc, s, p, y, x, first, warp, lane);
  // Réutilisation du partagé après la dernière lecture de l'entrée, puis entre les deux écritures.
#pragma unroll
  for (int px = 0; px < 2; ++px) {
    const int z = first + px;
    __syncthreads();
    cn::stage<kChannels, Rows, cn::Acc::kF16>(acc[px], s, p.bias + z * kChannels, warp, lane);
    __syncthreads();
    store_phase<Rows>(s, p, y, x, z);
  }
}

template <int Kc, int Rows, bool Phase, bool SkipRing, bool Ahead = false>
__global__ void __launch_bounds__(cn::kThreads, 2) conv_band(cn::Params p, int first_y) {
  static_assert(!Phase || (!SkipRing && !Ahead));
  static_assert(Kc == 32 || Kc == 64);
  extern __shared__ __align__(16) unsigned char bytes[];
  auto* s = reinterpret_cast<__half*>(bytes);
  constexpr auto kAcc = cn::Acc::kF16;
  constexpr int kRows = cn::kWarps * Rows, kChunks = 8, kStride = kChannels + 8;
  const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
  const int y = first_y + static_cast<int>(blockIdx.y) * kRows;
  const int x = static_cast<int>(blockIdx.x) * cn::kTW;
  const int z = static_cast<int>(blockIdx.z);
  cn::Frag<kAcc> acc[Rows * 2][kChunks];
  if constexpr (Phase) {
    cn::conv_sums<Kc, kChannels, 2, 1, Rows, cn::In::kNhwc, kAcc, false>(acc, s, p, y, x, z, 0, warp, lane);
  } else {
    sums_ring<Kc, Rows, Ahead>(acc, s, p, y, x, warp, lane);
  }
  __syncthreads();
  cn::stage<kChannels, Rows, kAcc>(acc, s, p.bias + static_cast<long>(z) * kChannels, warp, lane);
  __syncthreads();

  if constexpr (Phase) {
    store_phase<Rows>(s, p, y, x, z);
  } else {
    for (int i = static_cast<int>(threadIdx.x); i < kRows * cn::kTW * kChunks; i += cn::kThreads) {
      const int q = i / kChunks, c = (i % kChunks) * 8;
      const int yy = y + q / cn::kTW, xx = x + q % cn::kTW;
      if (yy >= p.oh || xx >= p.ow) continue;
      const uint4 v = *reinterpret_cast<const uint4*>(s + q * kStride + c);
      const long dst = static_cast<long>(SkipRing ? yy : yy & kRingMask) * p.ow + xx;
      const long skip = static_cast<long>(SkipRing ? yy & kRingMask : yy) * p.ow + xx;
      *reinterpret_cast<uint4*>(p.out + dst * p.out_ld + c) = cn::finish8(v, p, skip, c);
    }
  }
}

template <int Kc, int Rows, bool Phase, bool SkipRing, bool Ahead = false>
void launch_band(cn::Params p, int first, int last, cudaStream_t stream) {
  constexpr int kTile = Rows * cn::kWarps;
  constexpr int kSmem = cn::smem_bytes(Kc, kChannels, Phase ? 2 : 3, 1, Rows);
  const dim3 grid((p.ow + cn::kTW - 1) / cn::kTW, (last - first + kTile - 1) / kTile, Phase ? 4 : 1);
  p.oh = last;
  conv_band<Kc, Rows, Phase, SkipRing, Ahead><<<grid, cn::kThreads, kSmem, stream>>>(p, first);
}

struct Join {
  cn::Params residual_first, residual_second, up_first, up_second;
};

struct Config {
  bool residual_ahead;
  int residual_k, up_k, up_rows;
  bool add_ahead;
  bool share_phases;
};

template <int Kc, int Rows>
void launch_up_pair(cn::Params p, int first, int last, cudaStream_t stream) {
  constexpr int kTile = Rows * cn::kWarps;
  constexpr int kInput = (kTile + 1) * (cn::kTW + 2) * (Kc + 8);
  constexpr int kOutput = kTile * cn::kTW * (kChannels + 8);
  constexpr int kSmem = 2 * std::max(kInput, kOutput);
  static_assert(kSmem <= 48 * 1024);
  const dim3 grid((p.ow + cn::kTW - 1) / cn::kTW, (last - first + kTile - 1) / kTile, 2);
  p.oh = last;
  up_pair<Kc, Rows><<<grid, cn::kThreads, kSmem, stream>>>(p, first);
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
  constexpr int kResTile = 2 * cn::kWarps;
  const int up_tile = cfg.up_rows * cn::kWarps;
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
