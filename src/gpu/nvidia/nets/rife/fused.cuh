// Sections : Colle entre les blocs ; Fin du réseau.
//
// La colle de RIFE fusionné au point (nets/rife/kernels.h) : les 28 canaux de X_k en un point pleine
// résolution, depuis les Y des blocs précédents relevés en mémoire partagée (warp.cuh), l'entrée et les
// deux encodages. Partagée par la colle (fused_glue, nets/rife/fused_kernels.cu) et par la première
// convolution du dernier bloc du RIFE natif, qui la calcule à la volée et n'écrit de X que le flot
// (nets/rife/glue.cu) : les mêmes fonctions, donc les mêmes arrondis.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/warp/warp.cuh"
#include "gpu/nvidia/nets/rife/kernels.h"

// --- Colle entre les blocs ---

namespace kirari::gpu::cuda::glue {

// Canaux relevés par pixel de Y : 16 pour un flot seul (les 4 canaux de flot de Z à ses quatre parités), 56
// pour le dernier bloc (flot, masque, attributs : 52 canaux, complétés au pas HWC8).
constexpr int kFlowStride = 16;
constexpr int kLastStride = 56;

// Échelles du dernier bloc dans les découpages de RIFE 4.25 et 4.22 Lite.
template <int K>
__host__ __device__ constexpr int last_scales(int i) {
  static_assert(K == 3 || K == 4);
  return i < K - 3 ? 8 : 1 << (K - i);
}

// Z (DepthToSpace CRD de Y, facteur 2) lu dans un Y relevé : Z[c][zy][zx] = Y[4c + 2 (zy & 1) + (zx & 1)].
__device__ __forceinline__ float z_at(const warp::Staged& s, int c, int zy, int zx) {
  return __half2float(s.at(zy >> 1, zx >> 1)[4 * c + 2 * (zy & 1) + (zx & 1)]);
}

// Resize bilinéaire demi-pixel du canal c de Z au point pleine résolution, arrondi FP16 comme la sortie du
// Resize du graphe.
__device__ __forceinline__ float z_enlarge(const warp::Staged& s, int c, const warp::Axis& ax,
                                           const warp::Axis& ay) {
  return warp::rounded(warp::lerp2(z_at(s, c, ay.i0, ax.i0), z_at(s, c, ay.i0, ax.i1),
                                   z_at(s, c, ay.i1, ax.i0), z_at(s, c, ay.i1, ax.i1), ax, ay));
}

// Relève dans at la région du Y de f que lisent les points pleine résolution px × py : les 16 canaux de flot,
// ou les 52 du dernier bloc (last). Tous les fils du bloc participent ; l'appelant synchronise.
__device__ __forceinline__ warp::Staged stage_source(const FusedFlowSource& f, bool last, warp::Span px,
                                                     warp::Span py, __half* at, int scale = 0) {
  const float inv = 1.0F / static_cast<float>(scale == 0 ? f.scale : scale);
  const warp::Span zr = warp::coarse_span(py.lo, py.hi, inv, 2 * f.height);
  const warp::Span zc = warp::coarse_span(px.lo, px.hi, inv, 2 * f.width);
  const warp::Span rows{zr.lo >> 1, zr.hi >> 1};
  const warp::Span cols{zc.lo >> 1, zc.hi >> 1};
  const int stride = last ? kLastStride : kFlowStride;
  warp::stage_region(at, stride, static_cast<const __half*>(f.y), f.height, f.width, f.pitch, 0,
                     last ? 52 : 16, rows, cols);
  return {at, rows.lo, cols.lo, cols.hi - cols.lo + 1, stride};
}

// Le flot accumulé au point (px, py) (Add : sommes FP16 de chaque bloc, multiplié par l'échelle de son
// Resize) ; ax, ay : les axes du dernier bloc, que lisent le masque et les attributs.
template <int K, bool Fixed = false>
__device__ __forceinline__ void flow_at(const FusedGlueParams& p, const warp::Staged (&src)[K], int px,
                                        int py, float (&fl)[4], warp::Axis& ax, warp::Axis& ay) {
#pragma unroll
  for (int j = 0; j < K; ++j) {
    const FusedFlowSource& f = p.source[j];
    float scale = static_cast<float>(f.scale);
    if constexpr (Fixed) scale = static_cast<float>(last_scales<K>(j));
    const float inv = 1.0F / scale;
    ax = warp::coarse_axis(px, inv, 2 * f.width);
    ay = warp::coarse_axis(py, inv, 2 * f.height);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float r = z_enlarge(src[j], k, ax, ay) * scale;
      fl[k] = j == 0 ? r : warp::rounded(fl[k] + r);
    }
  }
}

// Canaux 0 à 13 : le warp des deux images (3 canaux chacune) et de leurs encodages (4 canaux chacun).
__device__ __forceinline__ void warped(const FusedGlueParams& p, int px, int py, const float (&fl)[4],
                                       float (&v)[28]) {
  const std::size_t plane = static_cast<std::size_t>(p.height) * static_cast<std::size_t>(p.width);
  const auto* input = static_cast<const __half*>(p.input);
  const warp::Bounds whole{0, 0, p.width, p.height};
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const warp::Tap tap = warp::tap_at(px, py, fl[2 * n], fl[2 * n + 1], whole);
    const auto* encode = static_cast<const __half*>(n == 0 ? p.encode : p.encode_b);
#pragma unroll
    for (int ch = 0; ch < 7; ++ch) {
      const __half* from = ch < 3 ? input + static_cast<std::size_t>(3 * n + ch) * plane
                                  : encode + static_cast<std::size_t>(ch - 3) * plane;
      v[ch < 3 ? 3 * n + ch : 6 + 4 * n + ch - 3] = warp::rounded(warp::bilinear(from, tap, p.width));
    }
  }
}

__device__ __forceinline__ void warped_hwc4(const FusedGlueParams& p, int px, int py, const float (&fl)[4],
                                            float (&v)[28]) {
  const std::size_t plane = static_cast<std::size_t>(p.height) * p.width;
  const auto* input = static_cast<const __half*>(p.input);
  const warp::Bounds bounds{0, 0, p.width, p.height};
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const warp::Tap tap = warp::tap_at(px, py, fl[2 * n], fl[2 * n + 1], bounds);
#pragma unroll
    for (int ch = 0; ch < 3; ++ch)
      v[3 * n + ch] = warp::rounded(warp::bilinear(input + (3 * n + ch) * plane, tap, p.width));
    const auto* image = static_cast<const uint2*>(n == 0 ? p.encode : p.encode_b);
    const int r0 = tap.y0 * p.width, r1 = tap.y1 * p.width;
    const uint2 a = image[r0 + tap.x0], b = image[r0 + tap.x1];
    const uint2 d = image[r1 + tap.x0], e = image[r1 + tap.x1];
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
      auto channel = [ch](uint2 t) {
        const std::uint32_t word = ch < 2 ? t.x : t.y;
        return __half2float(__ushort_as_half(static_cast<unsigned short>(word >> ((ch & 1) * 16))));
      };
      const float aa = channel(a), bb = channel(b), dd = channel(d), ee = channel(e);
      v[6 + 4 * n + ch] = warp::rounded((aa * (1.F - tap.wx) + bb * tap.wx) * (1.F - tap.wy) +
                                        (dd * (1.F - tap.wx) + ee * tap.wx) * tap.wy);
    }
  }
}

template <bool Packed>
__device__ __forceinline__ void warp_images(const FusedGlueParams& p, int x, int y, const float (&flow)[4],
                                            float (&values)[28]) {
  if constexpr (Packed)
    warped_hwc4(p, x, y, flow, values);
  else
    warped(p, x, y, flow, values);
}

// L'instant, à l'élément 0 du plan 6 de l'entrée (étape 5.2) : canal 14.
__device__ __forceinline__ float instant(const FusedGlueParams& p) {
  const std::size_t plane = static_cast<std::size_t>(p.height) * static_cast<std::size_t>(p.width);
  return __half2float(static_cast<const __half*>(p.input)[6 * plane]);
}

// Les 28 canaux de X au point pleine résolution (px, py) d'une entrée réduite d'un facteur d : warps,
// instant, masque et attributs du dernier bloc (canaux 15 à 23), flot accumulé × (1/d).
template <int K, bool Packed>
__device__ __forceinline__ void values(const FusedGlueParams& p, const warp::Staged (&src)[K], int px, int py,
                                       int d, float (&v)[28]) {
  float fl[4];
  warp::Axis ax{};
  warp::Axis ay{};
  flow_at<K>(p, src, px, py, fl, ax, ay);
  warp_images<Packed>(p, px, py, fl, v);
  v[14] = instant(p);
#pragma unroll
  for (int k = 0; k < 9; ++k) v[15 + k] = z_enlarge(src[K - 1], 4 + k, ax, ay);
  const float flow_scale = 1.0F / static_cast<float>(d);
#pragma unroll
  for (int k = 0; k < 4; ++k) v[24 + k] = warp::rounded(fl[k] * flow_scale);
}

}  // namespace kirari::gpu::cuda::glue

// --- Fin du réseau ---

// La fin de RIFE fusionné en un point pleine résolution (nets/rife/kernels.h) : le flot du dernier bloc
// ajouté au flot accumulé, puis l'image (warp des deux images, masque sigmoïde, mélange) ou le flot final et
// le masque. Partagée par la fin (fused_finish, nets/rife/fused_kernels.cu) et par la dernière couche du
// dernier bloc du RIFE natif, qui la fait dans son épilogue sans écrire Y (nets/rife/finish.cu) : les mêmes
// fonctions, donc les mêmes arrondis.

namespace kirari::gpu::cuda::finish {

// Le flot accumulé au pixel i : une lecture groupée de 8 octets en compact ou dans les canaux 24 à 27
// du pixel de X (HWC8), ou quatre lectures dans les plans de plane éléments.
__device__ __forceinline__ void accumulated(const FusedFinishParams& p, std::size_t i, std::size_t plane,
                                            float (&acc)[4]) {
  const auto* last_x = static_cast<const __half*>(p.x_last);
  if (p.x_pitch > 0) {
    const int first = p.x_pitch == kRifeCompactFlowPitch ? 0 : 24;
    const uint2 word =
        *reinterpret_cast<const uint2*>(last_x + i * static_cast<std::size_t>(p.x_pitch) + first);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&word.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&word.y));
    acc[0] = a.x;
    acc[1] = a.y;
    acc[2] = b.x;
    acc[3] = b.y;
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] = __half2float(last_x[static_cast<std::size_t>(24 + k) * plane + i]);
  }
}

// La fin au point (x, y), pixel i d'un plan de plane éléments : acc le flot accumulé, z les cinq canaux de Z
// du dernier bloc en ce point (son flot, puis le masque avant la sigmoïde).
__device__ __forceinline__ void at(const FusedFinishParams& p, int x, int y, std::size_t i, std::size_t plane,
                                   const float (&acc)[4], const float (&z)[5]) {
  using warp::rounded;
  float fl[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) fl[k] = rounded(acc[k] + z[k]);
  const float sig = rounded(1.0F / (1.0F + __expf(-z[4])));
  if (p.image == nullptr) {  // variante mouvement : le flot final et le masque
    auto* flow = static_cast<__half*>(p.flow);
    auto* out_mask = static_cast<__half*>(p.mask);
#pragma unroll
    for (int k = 0; k < 4; ++k) flow[static_cast<std::size_t>(k) * plane + i] = __float2half_rn(fl[k]);
    out_mask[i] = __float2half_rn(sig);
    return;
  }
  const auto* input = static_cast<const __half*>(p.input);
  float warped[2][3];
  const warp::Bounds window{p.window_left, p.window_top, p.window_left + p.window_width,
                            p.window_top + p.window_height};
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const warp::Tap tap = warp::tap_at(x, y, fl[2 * n], fl[2 * n + 1], window);
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
      const __half* source = input + static_cast<std::size_t>(3 * n + ch) * plane;
      warped[n][ch] = rounded(p.cubic != 0 ? warp::catmull_rom(source, tap, p.width, window)
                                           : warp::bilinear(source, tap, p.width));
    }
  }
  const float rest = rounded(1.0F - sig);
  auto* image = static_cast<__half*>(p.image);
#pragma unroll
  for (int ch = 0; ch < 3; ++ch)
    image[static_cast<std::size_t>(ch) * plane + i] =
        __float2half_rn(rounded(warped[0][ch] * sig) + rounded(warped[1][ch] * rest));
}

}  // namespace kirari::gpu::cuda::finish
