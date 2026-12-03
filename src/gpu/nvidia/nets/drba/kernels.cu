// Noyaux de DistilDRBA fusionné (voir nets/drba/kernels.h et kernels/spec/drba_fused.h).
#include <array>
#include <cmath>
#include <cstddef>
#include <cuda_fp16.h>
#include <limits>

#include "gpu/nvidia/nets/drba/kernels.h"
#include "gpu/nvidia/nets/drba/sampling.cuh"

namespace kirari::gpu::cuda {
namespace {

constexpr int kTimeChannel = 95;
constexpr int kFirstTimeChannel = 57;

using drba_sample::before_side;
using drba_sample::enlarge;
using drba_sample::read_z;
using drba_sample::rounded;
using drba_sample::sample;
using drba_sample::SourceZ;
using drba_sample::Tap;
using drba_sample::tap_of;
using drba_sample::TileZ;

// Les trois images : plan c (0..8) = img0 pair01[0..2], img1 pair01[3..5], img2 pair12[3..5].
__device__ __forceinline__ const __half* image_plane(const DrbaPreParams& p, int c) {
  const std::size_t plane = static_cast<std::size_t>(p.height) * static_cast<std::size_t>(p.width);
  const int image = c / 3;
  const int k = c % 3;
  const auto* pair01 = static_cast<const __half*>(p.pair01);
  const auto* pair12 = static_cast<const __half*>(p.pair12);
  if (image == 0) return pair01 + static_cast<std::size_t>(k) * plane;
  if (image == 1) return pair01 + static_cast<std::size_t>(3 + k) * plane;
  return pair12 + static_cast<std::size_t>(3 + k) * plane;
}

// Une grille par résolution. Chaque bloc connaît la ligne et le plan de sortie,
// sans diviser un indice par la surface ou la largeur à chaque fil.
template <bool ScalarTime, bool TimesOnly>
__global__ void __launch_bounds__(128)
    pre_kernel(DrbaPreParams p, __half* out, int s, int ow, int oh, int time_channel) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y);
  const int c = TimesOnly ? 9 : static_cast<int>(blockIdx.z);
  if (x >= ow) return;
  const auto width = static_cast<std::size_t>(p.width);
  const auto plane = static_cast<std::size_t>(oh) * static_cast<std::size_t>(ow);
  const auto pixel = static_cast<std::size_t>(y) * static_cast<std::size_t>(ow) + static_cast<std::size_t>(x);
  if (c == 9) {
    const auto* u = static_cast<const __half*>(p.pair01) + 6U * static_cast<std::size_t>(p.height) * width;
    const auto at =
        ScalarTime ? 0U : static_cast<std::size_t>(s * y) * width + static_cast<std::size_t>(s * x);
    out[static_cast<std::size_t>(time_channel) * plane + pixel] = __float2half_rn(2.F * __half2float(u[at]));
    return;
  }
  // Resize à demi-pixel : les quatre centres restent pondérés en FP32 dans le même ordre.
  const int base = s / 2 - 1;
  const auto* src = image_plane(p, c) + static_cast<std::size_t>(s * y + base) * width + s * x + base;
  const float v = (__half2float(src[0]) + __half2float(src[1]) + __half2float(src[width]) +
                   __half2float(src[width + 1])) *
                  .25F;
  out[static_cast<std::size_t>(c) * plane + pixel] = __float2half_rn(v);
}

template <bool ScalarTime, bool TimesOnly>
cudaError_t launch_pre(const DrbaPreParams& p, cudaStream_t stream) {
  constexpr unsigned kThreads = 128;
  const std::array reductions{p.reduce2, p.reduce1, p.reduce0};
  const std::array targets{p.x2, p.x1, p.x0};
  const std::array time_channels{p.compact_x2 ? kFirstTimeChannel : kTimeChannel, kTimeChannel,
                                 kFirstTimeChannel};
  for (std::size_t level = 0; level < reductions.size(); ++level) {
    const int s = reductions[level], w = p.width / s, h = p.height / s;
    const unsigned planes = (TimesOnly ? 0U : 9U) + (!ScalarTime || level == 2 ? 1U : 0U);
    if (planes == 0 || w == 0 || h == 0) continue;
    const dim3 grid((static_cast<unsigned>(w) + kThreads - 1) / kThreads, static_cast<unsigned>(h), planes);
    pre_kernel<ScalarTime, TimesOnly><<<grid, kThreads, 0, stream>>>(p, static_cast<__half*>(targets[level]),
                                                                     s, w, h, time_channels[level]);
    if (const auto error = cudaGetLastError(); error != cudaSuccess) return error;
  }
  return cudaSuccess;
}

__global__ void __launch_bounds__(256) post_kernel(DrbaPostParams p) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int h1 = p.enc_height / 2, w1 = p.enc_width / 2;  // X_1 : l'encodage au demi
  const int h0 = p.enc_height / 4, w0 = p.enc_width / 4;  // X_0 : au quart
  const std::size_t plane1 = static_cast<std::size_t>(h1) * static_cast<std::size_t>(w1);
  const std::size_t plane0 = static_cast<std::size_t>(h0) * static_cast<std::size_t>(w0);
  const std::size_t enc_plane =
      static_cast<std::size_t>(p.enc_height) * static_cast<std::size_t>(p.enc_width);
  std::size_t j = i;
  int d;
  int ow;
  std::size_t plane;
  __half* out;
  if (j < 48U * plane1) {
    d = 2, ow = w1, plane = plane1, out = static_cast<__half*>(p.x1) + 9U * plane1;
  } else if (j < 48U * plane1 + 48U * plane0) {
    j -= 48U * plane1, d = 4, ow = w0, plane = plane0, out = static_cast<__half*>(p.x0) + 9U * plane0;
  } else {
    return;
  }
  const int c = static_cast<int>(j / plane);
  const std::size_t r = j % plane;
  const int oy = static_cast<int>(r / static_cast<std::size_t>(ow));
  const int ox = static_cast<int>(r % static_cast<std::size_t>(ow));
  const int base = d / 2 - 1;
  const __half* src = static_cast<const __half*>(p.x2) + (9U + static_cast<std::size_t>(c)) * enc_plane;
  const std::size_t i00 = static_cast<std::size_t>(d * oy + base) * static_cast<std::size_t>(p.enc_width) +
                          static_cast<std::size_t>(d * ox + base);
  const float v = (__half2float(src[i00]) + __half2float(src[i00 + 1]) +
                   __half2float(src[i00 + static_cast<std::size_t>(p.enc_width)]) +
                   __half2float(src[i00 + static_cast<std::size_t>(p.enc_width) + 1])) *
                  0.25F;
  out[static_cast<std::size_t>(c) * plane + r] = __float2half_rn(v);
}

// Une grille par réduction évite les divisions par la surface et la largeur.
template <int Scale>
__global__ void __launch_bounds__(128) post_planes(DrbaPostParams p, __half* out) {
  const int w = p.enc_width / Scale, h = p.enc_height / Scale;
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y), c = static_cast<int>(blockIdx.z) + 9;
  if (x >= w) return;
  const auto stride = static_cast<std::size_t>(p.enc_width);
  constexpr int base = Scale / 2 - 1;
  const auto* src = static_cast<const __half*>(p.x2) +
                    (static_cast<std::size_t>(c) * p.enc_height + Scale * y + base) * stride + Scale * x +
                    base;
  const float avg = (__half2float(src[0]) + __half2float(src[1]) + __half2float(src[stride]) +
                     __half2float(src[stride + 1])) *
                    0.25F;
  out[(static_cast<std::size_t>(c) * h + y) * w + x] = __float2half_rn(avg);
}

template <int Scale>
cudaError_t launch_post_planes(const DrbaPostParams& p, void* dst, cudaStream_t stream) {
  constexpr unsigned threads = 128;
  const auto w = static_cast<unsigned>(p.enc_width / Scale), h = static_cast<unsigned>(p.enc_height / Scale);
  const dim3 grid((w + threads - 1) / threads, h, 48);
  post_planes<Scale><<<grid, threads, 0, stream>>>(p, static_cast<__half*>(dst));
  return cudaGetLastError();
}

constexpr int kGlueWidth = 32, kGlueHeight = 4, kGlueThreads = kGlueWidth * kGlueHeight;
constexpr int kPackedX2 = 112, kFirstDynamicX2 = 56, kPackedGroup = 8;
constexpr int kSharedStride = kGlueThreads + 1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
// Le code machine Blackwell a besoin de plus de 96 registres pour cette variante.
constexpr int kPackedGlueBlocks = 4;
#else
constexpr int kPackedGlueBlocks = 5;
#endif

// La lecture NCHW est contiguë par warp, la réécriture HWC8 groupée par 16 octets.
__device__ __forceinline__ void store_packed(__half* packed, const __half* values, int pixel, int width,
                                             int group, int first) {
  const int x = static_cast<int>(blockIdx.x) * kGlueWidth + pixel % kGlueWidth;
  const int y = static_cast<int>(blockIdx.y) * kGlueHeight + pixel / kGlueWidth;
  auto* out = packed + (y * width + x) * kPackedX2 + first + group * kPackedGroup;
  const auto pair = [&](int pair) {
    return static_cast<unsigned>(__half_as_ushort(values[(2 * pair) * kSharedStride])) |
           (static_cast<unsigned>(__half_as_ushort(values[(2 * pair + 1) * kSharedStride])) << 16U);
  };
  *reinterpret_cast<uint4*>(out) = make_uint4(pair(0), pair(1), pair(2), pair(3));
}

__global__ void __launch_bounds__(kGlueThreads)
    pack_x2_kernel(const __half* x, __half* packed, int width, int height) {
  const int thread = static_cast<int>(threadIdx.x);
  const int ox = static_cast<int>(blockIdx.x) * kGlueWidth + thread % kGlueWidth;
  const int oy = static_cast<int>(blockIdx.y) * kGlueHeight + thread / kGlueWidth;
  const int pixel = oy * width + ox, plane = width * height;
  __shared__ __half values[kFirstDynamicX2 * kSharedStride];
#pragma unroll 1
  for (int c = 0; c < kFirstDynamicX2; ++c) values[c * kSharedStride + thread] = x[c * plane + pixel];
  __syncthreads();
  constexpr int groups = kFirstDynamicX2 / kPackedGroup;
#pragma unroll 1
  for (int i = thread; i < groups * kGlueThreads; i += kGlueThreads) {
    const int p = i / groups, group = i % groups;
    store_packed(packed, values + group * kPackedGroup * kSharedStride + p, p, width, group, 0);
  }
}

template <bool Packed>
__global__ void __launch_bounds__(kGlueThreads, Packed ? kPackedGlueBlocks : 0)
    glue_kernel(DrbaGlueParams p) {
  const int ox = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int oy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if constexpr (!Packed) {
    if (ox >= p.width || oy >= p.height) return;
  }
  __shared__ __half tile[Packed ? (kPackedX2 - kFirstDynamicX2) * kSharedStride : 1];
  const int lane = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
  const std::size_t plane = static_cast<std::size_t>(p.height) * static_cast<std::size_t>(p.width);
  const std::size_t o =
      static_cast<std::size_t>(oy) * static_cast<std::size_t>(p.width) + static_cast<std::size_t>(ox);
  auto* x = static_cast<__half*>(p.x);
  const auto store = [&](int channel, __half value) {
    if constexpr (Packed)
      tile[(channel - kFirstDynamicX2) * kSharedStride + lane] = value;
    else
      x[static_cast<std::size_t>(channel) * plane + o] = value;
  };
  // Z du bloc précédent : à la moitié de la résolution de X_k.
  const SourceZ z{static_cast<const __half*>(p.y), p.height / 2, p.width / 2};
  const auto* pair01 = static_cast<const __half*>(p.pair01);
  const auto full_plane = static_cast<std::size_t>(p.full_height) * static_cast<std::size_t>(p.full_width);
  const float tau = 2.0F * __half2float(pair01[6 * full_plane]);
  const bool before = before_side(tau);

  // Flot (canaux 105-108) : Resize ×2 arrondi FP16, puis × 2 (exact).
  float flow[4];
  {
    float r[4];
    enlarge<4>(z, 0, 2, ox, oy, r);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      flow[k] = rounded(r[k] * 2.0F);
      store(105 + k, __float2half_rn(flow[k]));
    }
  }
  {
    float r[9];
    enlarge<9>(z, 4, 2, ox, oy, r);
#pragma unroll
    for (int k = 0; k < 9; ++k) store(96 + k, __float2half_rn(r[k]));
  }
  // Warps : n = 0 image 1 et f1 avec le flot 0-1 ; n = 1 image et f du côté choisi avec le flot 2-3.
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const Tap t = tap_of(ox, oy, flow[2 * n], flow[2 * n + 1], p.width, p.height);
    const int image = n == 0 ? 3 : (before ? 0 : 6);
    const int encoding = n == 0 ? 25 : (before ? 9 : 41);
#pragma unroll
    for (int k = 0; k < 3; ++k) store(57 + 3 * n + k, __float2half_rn(sample(x + (image + k) * plane, t)));
    for (int k = 0; k < 16; ++k)
      store(63 + 16 * n + k, __float2half_rn(sample(x + (encoding + k) * plane, t)));
  }
  if constexpr (Packed) {
    store(56, x[56 * plane + o]);
    store(kTimeChannel, p.scalar_time ? __float2half_rn(tau)
                                      : x[(p.compact_time ? kFirstTimeChannel : kTimeChannel) * plane + o]);
#pragma unroll
    for (int c = 109; c < kPackedX2; ++c) store(c, __ushort_as_half(0));
    __syncthreads();
    auto* packed = static_cast<__half*>(p.packed_x2);
    constexpr int groups = (kPackedX2 - kFirstDynamicX2) / kPackedGroup;
    for (int i = lane; i < groups * kGlueThreads; i += kGlueThreads) {
      const int j = i / groups, group = i % groups;
      store_packed(packed, tile + group * kPackedGroup * kSharedStride + j, j, p.width, group,
                   kFirstDynamicX2);
    }
  } else if (p.scalar_time) {
    store(kTimeChannel, __float2half_rn(tau));
  }
}

constexpr int kB1Height = 136, kB1Width = 240, kB1Pixels = kB1Height * kB1Width;
constexpr int kB1Threads = 128;

struct GlueResize2 {
  int i00, i01, i10, i11;
  float wx, wy;
};

__device__ __forceinline__ int glue_depth_index(int y, int x) {
  constexpr int w = kB1Width / 4, plane = kB1Height / 4 * w;
  return (2 * (y & 1) + (x & 1)) * plane + (y / 2) * w + x / 2;
}

__device__ __forceinline__ GlueResize2 glue_resize2(int x, int y) {
  // Les fractions .25 et .75 du Resize ×2 sont exactes aux bords de cette forme.
  const int x0 = min(max(0, x - 1) / 2, kB1Width / 2 - 1);
  const int y0 = min(max(0, y - 1) / 2, kB1Height / 2 - 1);
  const int x1 = min(x0 + 1, kB1Width / 2 - 1), y1 = min(y0 + 1, kB1Height / 2 - 1);
  const float wx = (x == 0 || x == kB1Width - 1) ? 0.F : ((x & 1) ? .25F : .75F);
  const float wy = (y == 0 || y == kB1Height - 1) ? 0.F : ((y & 1) ? .25F : .75F);
  return {glue_depth_index(y0, x0),
          glue_depth_index(y0, x1),
          glue_depth_index(y1, x0),
          glue_depth_index(y1, x1),
          wx,
          wy};
}

__device__ __forceinline__ float glue_sample_control(const __half* source, const GlueResize2& r, int plane) {
  const auto* head = source + plane * (kB1Pixels / 4);
  const float a = __half2float(head[r.i00]);
  const float b = __half2float(head[r.i01]);
  const float c = __half2float(head[r.i10]);
  const float d = __half2float(head[r.i11]);
  return rounded((a * (1.F - r.wx) + b * r.wx) * (1.F - r.wy) + (c * (1.F - r.wx) + d * r.wx) * r.wy);
}

// Les blocs des contrôles et des deux warps sont intercalés. Chaque groupe calcule
// ses propres prises de flot et ne lit aucun des plans écrits par les autres.
__global__ void __launch_bounds__(kB1Threads, 4) glue_b1_interleaved(DrbaGlueParams p) {
  const int group = static_cast<int>(blockIdx.x) % 3;
  const int pixel = static_cast<int>(blockIdx.x) / 3 * kB1Threads + static_cast<int>(threadIdx.x);
  if (pixel >= kB1Pixels) return;
  const int x = pixel % kB1Width, y = pixel / kB1Width;
  const auto control = glue_resize2(x, y);
  const auto* y0 = static_cast<const __half*>(p.y);
  auto* const out = static_cast<__half*>(p.x);
  const auto store = [&](int plane, float v) { out[plane * kB1Pixels + pixel] = __float2half_rn(v); };
  const auto time = [&]() {
    const auto num_pixels = static_cast<std::size_t>(p.full_height) * p.full_width;
    return 2.F * __half2float(static_cast<const __half*>(p.pair01)[6 * num_pixels]);
  };

  if (group == 0) {
#pragma unroll 2
    for (int c = 0; c < 4; ++c) store(105 + c, glue_sample_control(y0, control, c) * 2.F);
#pragma unroll 3
    for (int c = 4; c < 13; ++c) store(92 + c, glue_sample_control(y0, control, c));
    if (p.scalar_time) store(kTimeChannel, time());
    return;
  }

  const int side = group - 1;
  const float dx = rounded(glue_sample_control(y0, control, 2 * side) * 2.F);
  const float dy = rounded(glue_sample_control(y0, control, 2 * side + 1) * 2.F);
  const Tap warp = tap_of(x, y, dx, dy, kB1Width, kB1Height);
  const bool before = side != 0 && before_side(time());
  const int image = side == 0 ? 3 : before ? 0 : 6;
  const int encoding = side == 0 ? 25 : before ? 9 : 41;
#pragma unroll 3
  for (int c = 0; c < 3; ++c) store(57 + 3 * side + c, sample(out + (image + c) * kB1Pixels, warp));
#pragma unroll 4
  for (int c = 0; c < 16; ++c) store(63 + 16 * side + c, sample(out + (encoding + c) * kB1Pixels, warp));
}

constexpr int kFinishWidth = 32, kFinishHeight = 8;

// Le halo bilinéaire tient dans (taille du bloc / S + 2) par axe. La lecture FP16 vers FP32
// est commune à la tuile, et chaque pixel conserve son Resize et ses frontières d'arrondi.
template <int S>
__global__ void __launch_bounds__(256) finish_kernel(DrbaFinishParams p) {
  constexpr int tw = kFinishWidth / (S != 0 ? S : 4) + 2;
  constexpr int th = kFinishHeight / (S != 0 ? S : 4) + 2;
  constexpr int cells = tw * th;
  const int scale = S != 0 ? S : p.upscale;
  const SourceZ z{static_cast<const __half*>(p.y), p.height / scale, p.width / scale, p.y_pitch};
  __shared__ float inputs[S != 0 ? 5 * cells : 1];
  const int left = static_cast<int>(blockIdx.x) * (tw - 2) - 1;
  const int top = static_cast<int>(blockIdx.y) * (th - 2) - 1;
  if constexpr (S != 0) {
    static_assert(5 * cells <= kFinishWidth * kFinishHeight);
    const int thread = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
    if (thread < 5 * cells) {
      const int c = thread / cells, i = thread % cells;
      const int zy = max(0, min(z.zh - 1, top + i / tw));
      const int zx = max(0, min(z.zw - 1, left + i % tw));
      inputs[thread] = read_z(z, c, zy, zx);
    }
    __syncthreads();
  }
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.width || y >= p.height) return;
  const std::size_t plane = static_cast<std::size_t>(p.height) * static_cast<std::size_t>(p.width);
  const std::size_t o =
      static_cast<std::size_t>(y) * static_cast<std::size_t>(p.width) + static_cast<std::size_t>(x);
  float r[5];
  if constexpr (S != 0)
    enlarge<5>(TileZ<tw, th>{inputs, z.zh, z.zw, left, top}, 0, S, x, y, r);
  else
    enlarge<5>(z, 0, scale, x, y, r);
  float flow[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) flow[k] = rounded(r[k] * static_cast<float>(scale));
  const float sigmoid = rounded(1.0F / (1.0F + expf(-r[4])));
  if (p.flow != nullptr) {
    // Variante mouvement : flot et masque, le warp et le mélange se font après SPAN (kernels/spec/warp.h).
    auto* flow_out = static_cast<__half*>(p.flow);
#pragma unroll
    for (int k = 0; k < 4; ++k) flow_out[k * plane + o] = __float2half_rn(flow[k]);
    static_cast<__half*>(p.mask)[o] = __float2half_rn(sigmoid);
    return;
  }
  const auto* pair01 = static_cast<const __half*>(p.pair01);
  // Pondérer le premier warp tout de suite évite de garder deux triplets RGB non pondérés.
  float middle[3];
  {
    const Tap t = tap_of(x, y, flow[0], flow[1], p.width, p.height);
#pragma unroll
    for (int k = 0; k < 3; ++k) middle[k] = rounded(rounded(sample(pair01 + (3 + k) * plane, t)) * sigmoid);
  }
  const float complement = rounded(1.0F - sigmoid);
  const bool before = before_side(2.0F * __half2float(pair01[6 * plane]));
  const auto* side = before ? pair01 : static_cast<const __half*>(p.pair12) + 3 * plane;
  const Tap t = tap_of(x, y, flow[2], flow[3], p.width, p.height);
  auto* out = static_cast<__half*>(p.out);
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const float warped_side = rounded(sample(side + k * plane, t));
    out[k * plane + o] = __float2half_rn(middle[k] + rounded(warped_side * complement));
  }
}

template <int S, int Width, int Height>
__device__ __forceinline__ void enlarge_pair(const TileZ<Width, Height>& z, int x, int y, float (&r)[2][5]) {
  constexpr float inverse = 1.0F / S;
  const auto clipped = [](int pixel, int limit) {
    return fminf(fmaxf((static_cast<float>(pixel) + 0.5F) * inverse - 0.5F, 0.0F),
                 static_cast<float>(limit - 1));
  };
  const float sx = clipped(x, z.zw), sy = clipped(y, z.zh), sy_next = clipped(y + 1, z.zh);
  const int x0 = static_cast<int>(sx), y0 = static_cast<int>(sy);
  const int x1 = min(x0 + 1, z.zw - 1), y1 = min(y0 + 1, z.zh - 1);
  const float wx = sx - static_cast<float>(x0);
  const float wy0 = sy - static_cast<float>(y0), wy1 = sy_next - static_cast<float>(y0);
#pragma unroll
  for (int c = 0; c < 5; ++c) {
    const float a = read_z(z, c, y0, x0), b = read_z(z, c, y0, x1);
    const float d = read_z(z, c, y1, x0), e = read_z(z, c, y1, x1);
    const float h0 = a * (1.0F - wx) + b * wx;
    const float h1 = d * (1.0F - wx) + e * wx;
    r[0][c] = rounded(h0 * (1.0F - wy0) + h1 * wy0);
    r[1][c] = rounded(h0 * (1.0F - wy1) + h1 * wy1);
  }
}

__global__ void __launch_bounds__(128) finish_motion_pairs(DrbaFinishParams p) {
  constexpr int S = 4;
  constexpr int tw = kFinishWidth / S + 2, th = kFinishHeight / S + 2, cells = tw * th;
  const SourceZ z{static_cast<const __half*>(p.y), p.height / S, p.width / S, p.y_pitch};
  __shared__ float input[5 * cells];
  const int left = static_cast<int>(blockIdx.x) * (tw - 2) - 1;
  const int top = static_cast<int>(blockIdx.y) * (th - 2) - 1;
  const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
  for (int j = tid; j < 5 * cells; j += 128) {
    const int c = j / cells, i = j % cells;
    const int zy = max(0, min(z.zh - 1, top + i / tw));
    const int zx = max(0, min(z.zw - 1, left + i % tw));
    input[j] = read_z(z, c, zy, zx);
  }
  __syncthreads();
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int first = static_cast<int>(blockIdx.y) * kFinishHeight + 2 * static_cast<int>(threadIdx.y);
  if (x >= p.width || first >= p.height) return;
  const std::size_t plane = static_cast<std::size_t>(p.height) * static_cast<std::size_t>(p.width);
  float values[2][5];
  // La frontière du Resize demi-pixel se situe à une ligne paire pour S = 4.
  // Les deux lignes issues d'un même thread emploient les mêmes quatre entrées.
  enlarge_pair<S>(TileZ<tw, th>{input, z.zh, z.zw, left, top}, x, first, values);
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int y = first + j;
    const std::size_t o = static_cast<std::size_t>(y) * static_cast<std::size_t>(p.width) + x;
    const auto* r = values[j];
    auto* flow = static_cast<__half*>(p.flow);
#pragma unroll
    for (int k = 0; k < 4; ++k) flow[k * plane + o] = __float2half_rn(r[k] * static_cast<float>(S));
    static_cast<__half*>(p.mask)[o] = __float2half_rn(1.0F / (1.0F + expf(-r[4])));
  }
}

dim3 grid_for(int w, int h, dim3 block) {
  return dim3((static_cast<unsigned>(w) + block.x - 1) / block.x,
              (static_cast<unsigned>(h) + block.y - 1) / block.y);
}

unsigned blocks_for(std::size_t elements) {
  return static_cast<unsigned>((elements + 255U) / 256U);
}

}  // namespace

cudaError_t launch_drba_pre(const DrbaPreParams& params, cudaStream_t stream) {
  if (params.scalar_time)
    return params.times_only ? launch_pre<true, true>(params, stream)
                             : launch_pre<true, false>(params, stream);
  return params.times_only ? launch_pre<false, true>(params, stream)
                           : launch_pre<false, false>(params, stream);
}

cudaError_t launch_drba_post(const DrbaPostParams& params, cudaStream_t stream) {
  // Le gain est reproductible autour des formes 720p et 1080p avec réduction ×4.
  if (params.enc_width >= 256 && params.enc_width <= 480 && params.enc_height >= 128 &&
      params.enc_height <= 272) {
    if (const auto error = launch_post_planes<2>(params, params.x1, stream); error != cudaSuccess)
      return error;
    return launch_post_planes<4>(params, params.x0, stream);
  }
  const std::size_t enc =
      static_cast<std::size_t>(params.enc_height) * static_cast<std::size_t>(params.enc_width);
  post_kernel<<<blocks_for(48U * (enc / 4U + enc / 16U)), 256, 0, stream>>>(params);
  return cudaGetLastError();
}

cudaError_t launch_drba_glue(const DrbaGlueParams& params, cudaStream_t stream) {
  const dim3 block(kGlueWidth, kGlueHeight);
  const dim3 grid = grid_for(params.width, params.height, block);
  if (params.packed_x2 != nullptr) {
    if (params.width <= 0 || params.height <= 0 || params.width % kGlueWidth != 0 ||
        params.height % kGlueHeight != 0 ||
        params.height > std::numeric_limits<int>::max() / params.width / kPackedX2)
      return cudaErrorInvalidValue;
    glue_kernel<true><<<grid, block, 0, stream>>>(params);
  } else {
    glue_kernel<false><<<grid, block, 0, stream>>>(params);
  }
  return cudaGetLastError();
}

cudaError_t launch_drba_glue_b1_interleaved(const DrbaGlueParams& params, cudaStream_t stream) {
  if (params.width != kB1Width || params.height != kB1Height || params.full_width != 1920 ||
      params.full_height != 1088 || params.packed_x2 != nullptr || params.compact_time)
    return launch_drba_glue(params, stream);
  constexpr int tiles = (kB1Pixels + kB1Threads - 1) / kB1Threads;
  glue_b1_interleaved<<<3 * tiles, kB1Threads, 0, stream>>>(params);
  return cudaGetLastError();
}

namespace {

// Un fil par pixel et par groupe de huit canaux ; les canaux au-delà de channels valent zéro.
__global__ void planes_to_pixels(const __half* planes, __half* pixels, int channels, int pitch,
                                 long pixels_count) {
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int groups = pitch / 8;
  if (i >= pixels_count * groups) return;
  const long pixel = i / groups;
  const int c0 = static_cast<int>(i % groups) * 8;
  __align__(16) __half v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    v[j] = c0 + j < channels ? planes[static_cast<long>(c0 + j) * pixels_count + pixel] : __float2half(0.F);
  *reinterpret_cast<uint4*>(pixels + pixel * pitch + c0) = *reinterpret_cast<const uint4*>(v);
}

__global__ void pixels_to_planes(const __half* pixels, __half* planes, int channels, int pitch,
                                 long pixels_count) {
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= pixels_count * channels) return;
  const long pixel = i % pixels_count;
  const int c = static_cast<int>(i / pixels_count);
  planes[i] = pixels[pixel * pitch + c];
}

}  // namespace

cudaError_t launch_drba_planes_to_pixels(const void* planes, void* pixels, int channels, int pitch,
                                         int height, int width, cudaStream_t stream) {
  if (planes == nullptr || pixels == nullptr || pitch % 8 != 0 || channels > pitch || height <= 0 ||
      width <= 0)
    return cudaErrorInvalidValue;
  const long count = static_cast<long>(height) * width;
  const long threads = count * (pitch / 8);
  planes_to_pixels<<<static_cast<unsigned>((threads + 255) / 256), 256, 0, stream>>>(
      static_cast<const __half*>(planes), static_cast<__half*>(pixels), channels, pitch, count);
  return cudaGetLastError();
}

cudaError_t launch_drba_pixels_to_planes(const void* pixels, void* planes, int channels, int pitch,
                                         int height, int width, cudaStream_t stream) {
  if (planes == nullptr || pixels == nullptr || channels > pitch || height <= 0 || width <= 0)
    return cudaErrorInvalidValue;
  const long count = static_cast<long>(height) * width;
  const long threads = count * channels;
  pixels_to_planes<<<static_cast<unsigned>((threads + 255) / 256), 256, 0, stream>>>(
      static_cast<const __half*>(pixels), static_cast<__half*>(planes), channels, pitch, count);
  return cudaGetLastError();
}

cudaError_t launch_drba_pack_x2(const void* x2, void* packed, int height, int width, cudaStream_t stream) {
  if (x2 == nullptr || packed == nullptr || width <= 0 || height <= 0 || width % kGlueWidth != 0 ||
      height % kGlueHeight != 0 || height > std::numeric_limits<int>::max() / width / kPackedX2)
    return cudaErrorInvalidValue;
  const dim3 grid(static_cast<unsigned>(width / kGlueWidth), static_cast<unsigned>(height / kGlueHeight));
  pack_x2_kernel<<<grid, kGlueThreads, 0, stream>>>(static_cast<const __half*>(x2),
                                                    static_cast<__half*>(packed), width, height);
  return cudaGetLastError();
}

cudaError_t launch_drba_finish(const DrbaFinishParams& params, cudaStream_t stream) {
  const dim3 block(kFinishWidth, kFinishHeight);
  const dim3 grid = grid_for(params.width, params.height, block);
  if (params.shared_resize && params.upscale == 4 && params.y_pitch != 0 && params.flow != nullptr)
    finish_motion_pairs<<<grid, dim3(kFinishWidth, kFinishHeight / 2), 0, stream>>>(params);
  else if (params.shared_resize && params.upscale == 4)
    finish_kernel<4><<<grid, block, 0, stream>>>(params);
  else if (params.shared_resize && params.upscale == 8)
    finish_kernel<8><<<grid, block, 0, stream>>>(params);
  else
    finish_kernel<0><<<grid, block, 0, stream>>>(params);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda
