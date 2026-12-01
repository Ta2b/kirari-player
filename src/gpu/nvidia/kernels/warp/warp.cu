// Les noyaux du warp (warp.h) : le warp générique de la bibliothèque, puis le warp final et le mélange,
// calqués sur kernels/ref/warp.cpp.
#include <algorithm>
#include <cstdint>
#include <cuda_fp16.h>
#include <type_traits>

#include "gpu/nvidia/io/pixel_kernels.cuh"
#include "gpu/nvidia/kernels/warp/warp.cuh"
#include "gpu/nvidia/kernels/warp/warp.h"
#include "kernels/spec/poses.h"
#include "kernels/spec/warp.h"
#include "kernels/spec/warp_pan.h"

namespace kirari::gpu::cuda {

// === Warp générique (bibliothèque) ===
//
// Le warp générique de la bibliothèque (warp.h), sur les briques de warp.cuh. Un fil par pixel de
// sortie ; réduite, il parcourt ses 2 × 2 points d'échantillonnage. Pas de relèvement en mémoire partagée :
// les clients de ce point d'entrée ne sont pas sur le chemin le plus chaud (la colle de RIFE a son noyau).

namespace {

constexpr int kMaxChannels = 16;

// Le canal c d'un tenseur FP16 de height × width points, en plans ou par point.
__device__ __forceinline__ float element(const __half* t, int height, int width, int pitch, int c, int y,
                                         int x) {
  const std::int64_t point = static_cast<std::int64_t>(y) * width + x;
  return __half2float(pitch == 0 ? t[static_cast<std::int64_t>(c) * height * width + point]
                                 : t[point * pitch + c]);
}

// Le canal c d'une grille grossière agrandie au point pleine résolution (px, py).
__device__ __forceinline__ float enlarged(const __half* t, int height, int width, int pitch, int c,
                                          const warp::Axis& ax, const warp::Axis& ay) {
  return warp::lerp2(element(t, height, width, pitch, c, ay.i0, ax.i0),
                     element(t, height, width, pitch, c, ay.i0, ax.i1),
                     element(t, height, width, pitch, c, ay.i1, ax.i0),
                     element(t, height, width, pitch, c, ay.i1, ax.i1), ax, ay);
}

// Spécialisé sur le filtre, et __maxnreg__ au lieu de __launch_bounds__ : nvcc 13 débordait sinon de quelques
// octets (--warn-on-spills) à 64 registres sur sm_89 et sm_120.
template <bool Cubic>
__global__ void __maxnreg__(128)
    warp_planes(WarpPlanesParams p, warp::Bounds window, int out_width, int out_height) {
  const int ox = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int oy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (ox >= out_width || oy >= out_height) return;
  const int d = p.reduce;
  const int taps = d > 1 ? 2 : 1;
  const int base = d > 1 ? d / 2 - 1 : 0;
  const auto* image = static_cast<const __half*>(p.image);
  const auto* fallback = static_cast<const __half*>(p.fallback);
  const auto* flow = static_cast<const __half*>(p.flow.planes);
  const auto* confidence = static_cast<const __half*>(p.confidence);
  const std::int64_t plane = static_cast<std::int64_t>(p.height) * p.width;
  const float inv = 1.0F / static_cast<float>(p.flow.scale);

  float acc[kMaxChannels];
#pragma unroll
  for (int c = 0; c < kMaxChannels; ++c) acc[c] = 0.0F;
  float conf_sum = 0.0F;
  for (int ty = 0; ty < taps; ++ty) {
    for (int tx = 0; tx < taps; ++tx) {
      const int px = d * ox + base + tx;
      const int py = d * oy + base + ty;
      float dx = 0.0F;
      float dy = 0.0F;
      float conf = 1.0F;
      if (flow != nullptr) {
        const warp::Axis ax = warp::coarse_axis(px, inv, p.flow.width);
        const warp::Axis ay = warp::coarse_axis(py, inv, p.flow.height);
        dx = enlarged(flow, p.flow.height, p.flow.width, p.flow.pitch, p.flow.channel, ax, ay) * p.flow.gain;
        dy = enlarged(flow, p.flow.height, p.flow.width, p.flow.pitch, p.flow.channel + 1, ax, ay) *
             p.flow.gain;
        if (confidence != nullptr)
          conf = fminf(fmaxf(enlarged(confidence, p.flow.height, p.flow.width, 0, 0, ax, ay), 0.0F), 1.0F);
      } else {
        const float fx = static_cast<float>(px);
        const float fy = static_cast<float>(py);
        dx = p.flow.affine[0] + p.flow.affine[1] * fx + p.flow.affine[2] * fy;
        dy = p.flow.affine[3] + p.flow.affine[4] * fx + p.flow.affine[5] * fy;
      }
      const warp::Tap tap = warp::tap_at(px, py, dx, dy, window);
      const std::int64_t at = static_cast<std::int64_t>(py) * p.width + px;
#pragma unroll
      for (int c = 0; c < kMaxChannels; ++c) {
        if (c < p.channels) {
          const __half* src = image + c * plane;
          float v = Cubic ? warp::catmull_rom(src, tap, p.width, window) : warp::bilinear(src, tap, p.width);
          if (fallback != nullptr) v = conf * v + (1.0F - conf) * __half2float(fallback[c * plane + at]);
          acc[c] += v;
        }
      }
      conf_sum += conf;
    }
  }
  const float norm = 1.0F / static_cast<float>(taps * taps);
  const std::int64_t o = static_cast<std::int64_t>(oy) * out_width + ox;
  auto* out = static_cast<__half*>(p.out);
#pragma unroll
  for (int c = 0; c < kMaxChannels; ++c) {
    if (c < p.channels) {
      const __half h = __float2half_rn(acc[c] * norm);
      if (p.out_pitch == 0) {
        out[static_cast<std::int64_t>(c) * out_height * out_width + o] = h;
      } else {
        out[o * p.out_pitch + c] = h;
      }
    }
  }
  if (p.confidence_out != nullptr)
    static_cast<__half*>(p.confidence_out)[o] = __float2half_rn(conf_sum * norm);
}

// Les paramètres que le noyau lit sans les borner lui-même : tout le reste (flot hors image, grille de flot
// de taille quelconque) est borné à la lecture.
bool valid_shape(const WarpPlanesParams& p) {
  return p.image != nullptr && p.out != nullptr && p.channels >= 1 && p.channels <= kMaxChannels &&
         p.height > 0 && p.width > 0 && p.reduce >= 1 && (p.reduce == 1 || p.reduce % 2 == 0) &&
         p.width / p.reduce > 0 && p.height / p.reduce > 0 && (p.out_pitch == 0 || p.out_pitch >= p.channels);
}

// Fenêtre vide : l'image entière ; sinon dedans.
bool valid_window(const WarpPlanesParams& p) {
  return p.window_width <= 0 || p.window_height <= 0 ||
         (p.window_left >= 0 && p.window_top >= 0 && p.window_left + p.window_width <= p.width &&
          p.window_top + p.window_height <= p.height);
}

// Flot tensoriel : une grille non vide et dx, dy dans le pas ; la confiance n'existe que sur elle.
bool valid_flow(const WarpPlanesParams& p) {
  const WarpFlow& f = p.flow;
  if (f.planes == nullptr) return p.confidence == nullptr;
  return f.height > 0 && f.width > 0 && f.scale >= 1 && f.channel >= 0 &&
         (f.pitch == 0 || f.channel + 2 <= f.pitch);
}

}  // namespace

cudaError_t launch_warp_planes(const WarpPlanesParams& params, cudaStream_t stream) {
  const WarpPlanesParams& p = params;
  if (!valid_shape(p) || !valid_window(p) || !valid_flow(p)) return cudaErrorInvalidValue;
  warp::Bounds window{0, 0, p.width, p.height};
  if (p.window_width > 0 && p.window_height > 0)
    window = {p.window_left, p.window_top, p.window_left + p.window_width, p.window_top + p.window_height};
  const int out_width = p.width / p.reduce;
  const int out_height = p.height / p.reduce;
  const dim3 block(32, 8);
  const dim3 grid((static_cast<unsigned>(out_width) + 31U) / 32U,
                  (static_cast<unsigned>(out_height) + 7U) / 8U);
  if (p.cubic != 0) {
    warp_planes<true><<<grid, block, 0, stream>>>(params, window, out_width, out_height);
  } else {
    warp_planes<false><<<grid, block, 0, stream>>>(params, window, out_width, out_height);
  }
  return cudaGetLastError();
}

// === Warp final et mélange ===

namespace {

// --- RVB intercalé du warp ×3 ---

struct CatmullPacked {
  __device__ static void sample_n(const Planes& t, int, float x, float y, float (&out)[3]) {
    const auto f = CatmullRom::footprint(t, x, y);
    const auto corner = static_cast<std::size_t>(t.oy) * t.plane_w + t.ox;
    const auto* src = reinterpret_cast<const uint2*>(t.data) + corner;
    float sum[3]{};
    float lo[3]{3.0e38F, 3.0e38F, 3.0e38F};
    float hi[3]{-3.0e38F, -3.0e38F, -3.0e38F};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float row[3]{};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const auto color = __ldg(src + f.rows[j] + f.cols[i]);
        const float v[3]{
            __half2float(__ushort_as_half(static_cast<unsigned short>(color.x))),
            __half2float(__ushort_as_half(static_cast<unsigned short>(color.x >> 16))),
            __half2float(__ushort_as_half(static_cast<unsigned short>(color.y))),
        };
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          row[c] += v[c] * f.wx[i];
          if ((i == 1 || i == 2) && (j == 1 || j == 2)) {
            lo[c] = fminf(lo[c], v[c]);
            hi[c] = fmaxf(hi[c], v[c]);
          }
        }
      }
#pragma unroll
      for (int c = 0; c < 3; ++c) sum[c] += row[c] * f.wy[j];
    }
#pragma unroll
    for (int c = 0; c < 3; ++c) out[c] = fminf(fmaxf(sum[c], lo[c]), hi[c]);
  }
};

__global__ void pack_rgb(const __half* src, uint2* dst, std::size_t count) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const unsigned r = __half_as_ushort(src[i]);
  const unsigned g = __half_as_ushort(src[i + count]);
  const unsigned b = __half_as_ushort(src[i + 2 * count]);
  dst[i] = uint2{r | (g << 16), b};
}

// --- Lectures du flot et des images ---

constexpr int kBlock = 16;

dim3 grid_for(int width, int height) {
  return dim3(static_cast<unsigned>((width + kBlock - 1) / kBlock),
              static_cast<unsigned>((height + kBlock - 1) / kBlock));
}

__device__ Planes motion_planes(const WarpBlendParams& p, const void* data) {
  return Planes{.data = static_cast<const __half*>(data),
                .plane_w = p.plane_width,
                .plane_h = p.plane_height,
                .ox = p.window_x,
                .oy = p.window_y,
                .fw = p.window_width,
                .fh = p.window_height};
}

__device__ Planes image_planes(const WarpBlendParams& p, const void* data) {
  return Planes{.data = static_cast<const __half*>(data),
                .plane_w = p.width,
                .plane_h = p.height,
                .fw = p.width,
                .fh = p.height};
}

// L'instant réglé du pixel (u, v) pour garder les poses (keeping_poses de ref/warp.cpp). at_uv : les quatre
// canaux du flot lus en (u, v), les mêmes à chaque itération ; chaque point se lit en une fois (sample_n),
// même résultat que canal par canal.
// --- Instant des poses ---

template <typename S>
__device__ float pose_time_at(const WarpBlendParams& p, float u, float v, const float (&at_uv)[4]) {
  const Planes flow = motion_planes(p, p.flow);
  const Planes previous = motion_planes(p, p.previous_flow);
  const float t = p.time;
  float tp = t;
  for (int k = 0; k < kernels::kPoseIterations; ++k) {
    const float u2 = u - ((1.0F - tp) * at_uv[0] + tp * at_uv[2]);
    const float v2 = v - ((1.0F - tp) * at_uv[1] + tp * at_uv[3]);
    float at2[4];
    S::sample_n(flow, 0, u2, v2, at2);
    const float dx = at2[2] - at2[0];
    const float dy = at2[3] - at2[1];
    float before = 0.0F;
    if (p.previous_flow != nullptr) {
      const float ax = u - tp * dx;
      const float ay = v - tp * dy;
      float qx = ax;
      float qy = ay;
      for (int step = 0; step < 2; ++step) {
        float back[2];
        S::sample_n(previous, 2, qx, qy, back);
        qx = ax - back[0];
        qy = ay - back[1];
      }
      float at_q[4];
      S::sample_n(previous, 0, qx, qy, at_q);
      before = hypotf(at_q[2] - at_q[0], at_q[3] - at_q[1]);
    }
    const float now = hypotf(dx, dy);
    const float r = (before + kernels::kPoseEpsilon) / (before + now + 2.0F * kernels::kPoseEpsilon);
    // kernels::pose_time, réécrit ici : nvcc n'appelle pas une fonction constexpr de l'hôte.
    const float timed = t < 0.5F ? 2.0F * t * r : 1.0F - 2.0F * (1.0F - t) * r;
    tp = fminf(fmaxf(timed, kernels::kPoseTimeLimit), 1.0F - kernels::kPoseTimeLimit);
  }
  return tp;
}

// Le déplacement d'un pixel de la sortie vers a et vers b, en pixels de la fenêtre du mouvement, et le poids
// de a au mélange.
// --- Mélange des deux images ---

struct Shift {
  float ax = 0.0F;
  float ay = 0.0F;
  float bx = 0.0F;
  float by = 0.0F;
  float weight = 0.5F;
};

// Les deux images lues au déplacement du pixel (x, y), mises à l'échelle de la sortie, puis mélangées.
template <typename S, bool kCubic, bool Packed = false>
__device__ void blend_images(const WarpBlendParams& p, int x, int y, const Shift& m, float* rgb) {
  const float sx = static_cast<float>(p.width) / static_cast<float>(p.window_width);
  const float sy = static_cast<float>(p.height) / static_cast<float>(p.window_height);
  const Planes a = image_planes(p, p.a);
  const Planes b = image_planes(p, p.b);
  const float fx = static_cast<float>(x);
  const float fy = static_cast<float>(y);
  using Cubic = std::conditional_t<Packed, CatmullPacked, CatmullRom>;
  using Image = std::conditional_t<kCubic, Cubic, S>;
  if constexpr (kCubic && std::is_same_v<S, Exact>) {
    float va[3];
    float vb[3];
    Image::sample_n(a, 0, fx + sx * m.ax, fy + sy * m.ay, va);
    Image::sample_n(b, 0, fx + sx * m.bx, fy + sy * m.by, vb);
#pragma unroll
    for (int c = 0; c < 3; ++c) rgb[c] = va[c] * m.weight + vb[c] * (1.0F - m.weight);
  } else {
    for (int c = 0; c < 3; ++c) {
      const float va = Image::sample(a, c, fx + sx * m.ax, fy + sy * m.ay);
      const float vb = Image::sample(b, c, fx + sx * m.bx, fy + sy * m.by);
      rgb[c] = va * m.weight + vb * (1.0F - m.weight);
    }
  }
}

// Mouvement d'ensemble (kernels/spec/warp_pan.h) : le flot lu f remplacé par la translation de la paire à
// l'instant du flot (pan_time : le milieu, ou time avec at_instant), en pixels de la fenêtre, là où il est
// petit et proche d'elle. Hors ligne : à un instant variable, la fonction mise en ligne fait déborder les
// registres du noyau filtré en Catmull-Rom (128, sm_120, --warn-on-spills) ; l'appel n'a lieu qu'avec le
// mouvement d'ensemble.
__device__ __noinline__ void pan_substitute(const WarpBlendParams& p, float sx, float sy, float (&f)[4]) {
  if (p.pan == nullptr || __ldg(p.pan + 2) < 0.5F) return;
  const float dx = __ldg(p.pan);
  const float dy = __ldg(p.pan + 1);
  const float s = p.pan_time;
  const float g[4] = {-s * dx / sx, -s * dy / sy, (1.0F - s) * dx / sx, (1.0F - s) * dy / sy};
  float m = 0.0F;
  float e = 0.0F;
  for (int c = 0; c < 4; ++c) {
    m = fmaxf(m, fabsf(f[c]));
    e = fmaxf(e, fabsf(f[c] - g[c]));
  }
  if (m < kernels::kPanFlowLimit && e < kernels::kPanAgreement)
    for (int c = 0; c < 4; ++c) f[c] = g[c];
}

// L'instant réglé lu dans le champ de launch_pose_field, en bilinéaire entre les points du flot, borné à la
// fenêtre comme Exact.
__device__ float pose_field_at(const WarpBlendParams& p, float u, float v) {
  u = fminf(fmaxf(u, 0.0F), static_cast<float>(p.window_width - 1));
  v = fminf(fmaxf(v, 0.0F), static_cast<float>(p.window_height - 1));
  const int x0 = static_cast<int>(u);
  const int y0 = static_cast<int>(v);
  const int x1 = min(x0 + 1, p.window_width - 1);
  const int y1 = min(y0 + 1, p.window_height - 1);
  const float fx = u - static_cast<float>(x0);
  const float fy = v - static_cast<float>(y0);
  const float* top = p.pose_field + y0 * p.window_width;
  const float* bottom = p.pose_field + y1 * p.window_width;
  const float a = __ldg(top + x0) * (1.0F - fx) + __ldg(top + x1) * fx;
  const float b = __ldg(bottom + x0) * (1.0F - fx) + __ldg(bottom + x1) * fx;
  return a * (1.0F - fy) + b * fy;
}

// kernels::slow_fade_weight, réécrit ici : nvcc n'appelle pas une fonction constexpr de l'hôte.
__device__ float slow_fade(float d) {
  const float s =
      fminf(fmaxf((d - kernels::kSlowFadeLo) / (kernels::kSlowFadeHi - kernels::kSlowFadeLo), 0.0F), 1.0F);
  return s * s * (3.0F - 2.0F * s);
}

// Les trois canaux du pixel (x, y) de la sortie : mouvement lu dans la fenêtre, puis les deux
// images déformées et mélangées. kCubic : les images lues par Catmull-Rom (option cubic, éteinte par
// défaut), dans des noyaux à eux.
// --- Le pixel et les noyaux ---

template <typename S, bool kCubic, bool Packed = false>
__device__ void warp_pixel(const WarpBlendParams& p, int x, int y, float* rgb) {
  const Planes flow = motion_planes(p, p.flow);
  const Planes mask = motion_planes(p, p.mask);
  const float sx = static_cast<float>(p.width) / static_cast<float>(p.window_width);
  const float sy = static_cast<float>(p.height) / static_cast<float>(p.window_height);
  const float u = (static_cast<float>(x) + 0.5F) / sx - 0.5F;
  const float v = (static_cast<float>(y) + 0.5F) / sy - 0.5F;
  float ax;
  float ay;
  float bx;
  float by;
  float weight;
  float at_uv[4];
  S::sample_n(flow, 0, u, v, at_uv);
  const bool pan = p.pan != nullptr && !p.keep_poses;
  if (pan) pan_substitute(p, sx, sy, at_uv);
  if (!p.from_middle) {
    ax = at_uv[0];
    ay = at_uv[1];
    bx = at_uv[2];
    by = at_uv[3];
    weight = S::sample(mask, 0, u, v);
    if (pan) {  // sous un demi-pixel, le masque glisse vers le fondu (ln((1 − t) / t), nul à t = 1/2)
      const float mm = fminf(fmaxf(weight, kernels::kMaskEpsilon), 1.0F - kernels::kMaskEpsilon);
      const float w = slow_fade(hypotf(bx - ax, by - ay));
      const float t = p.time;
      weight = 1.0F / (1.0F + expf(-(w * logf(mm / (1.0F - mm)) + (1.0F - w) * logf((1.0F - t) / t))));
    }
  } else {
    float t = p.time;
    if (p.keep_poses && p.pose_field != nullptr) {
      t = pose_field_at(p, u, v);
    } else if (p.keep_poses) {
      t = pose_time_at<Exact>(p, u, v, at_uv);
    }
    const float u2 = u - ((1.0F - t) * at_uv[0] + t * at_uv[2]);
    const float v2 = v - ((1.0F - t) * at_uv[1] + t * at_uv[3]);
    float at2[4];
    S::sample_n(flow, 0, u2, v2, at2);
    if (pan) pan_substitute(p, sx, sy, at2);
    const float tx = at2[2] - at2[0];
    const float ty = at2[3] - at2[1];
    const float mm =
        fminf(fmaxf(S::sample(mask, 0, u2, v2), kernels::kMaskEpsilon), 1.0F - kernels::kMaskEpsilon);
    float z = kernels::kBlendLawA * logf(mm / (1.0F - mm)) + kernels::kBlendLawB * logf((1.0F - t) / t) +
              kernels::kBlendLawC;
    if (pan) {
      const float w = slow_fade(hypotf(tx, ty));
      z = w * z + (1.0F - w) * logf((1.0F - t) / t);
    }
    ax = -t * tx;
    ay = -t * ty;
    bx = (1.0F - t) * tx;
    by = (1.0F - t) * ty;
    weight = 1.0F / (1.0F + expf(-z));
  }
  blend_images<S, kCubic, Packed>(p, x, y, Shift{.ax = ax, .ay = ay, .bx = bx, .by = by, .weight = weight},
                                  rgb);
}

template <bool kCubic, bool Packed = false>
__global__ void __launch_bounds__(kPixelThreads, kHeavyBlocksPerSm) warp_blend(WarpBlendParams p) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.width || y >= p.height) return;
  float rgb[3];
  warp_pixel<Exact, kCubic, Packed>(p, x, y, rgb);
  if (p.surface.object != 0) {
    store_ring(p.surface, x, y, __float2half_rn(rgb[0]), __float2half_rn(rgb[1]), __float2half_rn(rgb[2]));
    return;
  }
  auto* out = static_cast<__half*>(p.out);
  const std::size_t plane = static_cast<std::size_t>(p.width) * static_cast<std::size_t>(p.height);
  const std::size_t i =
      static_cast<std::size_t>(y) * static_cast<std::size_t>(p.width) + static_cast<std::size_t>(x);
  for (int c = 0; c < 3; ++c) out[static_cast<std::size_t>(c) * plane + i] = __float2half_rn(rgb[c]);
}

__global__ void __launch_bounds__(kPixelThreads, kPixelBlocksPerSm) flow_max(FlowMaxParams p) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  __shared__ unsigned int bins[kernels::kFlowBins];
  const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
  for (int b = tid; b < kernels::kFlowBins; b += static_cast<int>(blockDim.x * blockDim.y)) bins[b] = 0U;
  __syncthreads();
  if (x < p.window_width && y < p.window_height) {
    float m = 0.0F;
    const auto* flow = static_cast<const __half*>(p.flow);
    const std::size_t plane =
        static_cast<std::size_t>(p.plane_width) * static_cast<std::size_t>(p.plane_height);
    const std::size_t i = static_cast<std::size_t>(p.window_y + y) * static_cast<std::size_t>(p.plane_width) +
                          static_cast<std::size_t>(p.window_x + x);
    for (int c = 0; c < 4; ++c)
      m = fmaxf(m, fabsf(__half2float(flow[static_cast<std::size_t>(c) * plane + i])));
    // Même case que kernels::flow_bin (le quart de pixel est exact en flottant).
    const float scaled = m * 4.0F;
    atomicAdd(&bins[scaled >= 255.0F ? 255 : static_cast<int>(scaled)], 1U);
  }
  __syncthreads();
  // L'histogramme du bloc s'ajoute à celui de la paire.
  for (int b = tid; b < kernels::kFlowBins; b += static_cast<int>(blockDim.x * blockDim.y)) {
    if (bins[b] != 0U) atomicAdd(&p.result[b], bins[b]);
  }
}

}  // namespace

// Mouvement d'ensemble (kernels/spec/warp_pan.h) : un bloc de 16 × 16 fils, kPanGrid² points, réduction en
// mémoire partagée. La validité ne dépend que des gradients de a : la même à chaque itération.
// --- Mouvement d'ensemble ---

__device__ float pan_luma(const __half* img, int plane, int width, int x, int y) {
  const int i = y * width + x;
  return kernels::kPanLumaR * __half2float(img[i]) + kernels::kPanLumaG * __half2float(img[plane + i]) +
         kernels::kPanLumaB * __half2float(img[2 * plane + i]);
}

__device__ float pan_luma_bilinear(const __half* img, int plane, int width, int height, float x, float y) {
  x = fminf(fmaxf(x, 0.0F), static_cast<float>(width - 1));
  y = fminf(fmaxf(y, 0.0F), static_cast<float>(height - 1));
  const int x0 = static_cast<int>(x);
  const int y0 = static_cast<int>(y);
  const int x1 = min(x0 + 1, width - 1);
  const int y1 = min(y0 + 1, height - 1);
  const float fx = x - static_cast<float>(x0);
  const float fy = y - static_cast<float>(y0);
  const float top =
      pan_luma(img, plane, width, x0, y0) * (1.0F - fx) + pan_luma(img, plane, width, x1, y0) * fx;
  const float bottom =
      pan_luma(img, plane, width, x0, y1) * (1.0F - fx) + pan_luma(img, plane, width, x1, y1) * fx;
  return top * (1.0F - fy) + bottom * fy;
}

// kernels::pan_point, réécrit ici (constexpr de l'hôte).
__device__ int pan_point(int i, int n) {
  const int m = max(4, n / 12);
  return m + (i * (n - 2 * m)) / kernels::kPanGrid;
}

constexpr int kPanThreads = kBlock * kBlock;
constexpr int kPanPerThread = kernels::kPanGrid * kernels::kPanGrid / kPanThreads;

__global__ void __launch_bounds__(kPanThreads) pan_global(WarpBlendParams p, float* out) {
  __shared__ float sums[5][kPanThreads];
  __shared__ float shift[3];
  const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
  const auto* a = static_cast<const __half*>(p.a);
  const auto* b = static_cast<const __half*>(p.b);
  const int plane = p.width * p.height;
  float la[kPanPerThread];
  float gx[kPanPerThread];
  float gy[kPanPerThread];
  int px[kPanPerThread];
  int py[kPanPerThread];
  for (int k = 0; k < kPanPerThread; ++k) {
    const int q = tid + k * kPanThreads;
    px[k] = pan_point(q % kernels::kPanGrid, p.width);
    py[k] = pan_point(q / kernels::kPanGrid, p.height);
    la[k] = pan_luma(a, plane, p.width, px[k], py[k]);
    gx[k] = 0.5F *
            (pan_luma(a, plane, p.width, px[k] + 1, py[k]) - pan_luma(a, plane, p.width, px[k] - 1, py[k]));
    gy[k] = 0.5F *
            (pan_luma(a, plane, p.width, px[k], py[k] + 1) - pan_luma(a, plane, p.width, px[k], py[k] - 1));
  }
  if (tid == 0) {
    shift[0] = 0.0F;
    shift[1] = 0.0F;
    shift[2] = 0.0F;
  }
  __syncthreads();
  for (int it = 0; it < kernels::kPanIterations; ++it) {
    const float dx = shift[0];
    const float dy = shift[1];
    float s[5] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    for (int k = 0; k < kPanPerThread; ++k) {
      const float r = pan_luma_bilinear(b, plane, p.width, p.height, static_cast<float>(px[k]) + dx,
                                        static_cast<float>(py[k]) + dy) -
                      la[k];
      s[0] += gx[k] * gx[k];
      s[1] += gx[k] * gy[k];
      s[2] += gy[k] * gy[k];
      s[3] += gx[k] * r;
      s[4] += gy[k] * r;
    }
    for (int c = 0; c < 5; ++c) sums[c][tid] = s[c];
    __syncthreads();
    for (int h = kPanThreads / 2; h > 0; h >>= 1) {
      if (tid < h)
        for (int c = 0; c < 5; ++c) sums[c][tid] += sums[c][tid + h];
      __syncthreads();
    }
    if (tid == 0) {
      const float sxx = sums[0][0];
      const float sxy = sums[1][0];
      const float syy = sums[2][0];
      const float det = sxx * syy - sxy * sxy;
      const bool valid = det > kernels::kPanDetRatio * (sxx + syy) * (sxx + syy) && det > 0.0F;
      if (valid) {
        shift[0] = dx - (syy * sums[3][0] - sxy * sums[4][0]) / det;
        shift[1] = dy - (sxx * sums[4][0] - sxy * sums[3][0]) / det;
      }
      shift[2] = valid ? 1.0F : 0.0F;
    }
    __syncthreads();
    if (shift[2] < 0.5F) break;
  }
  if (tid == 0) {
    out[0] = shift[0];
    out[1] = shift[1];
    out[2] = shift[2] > 0.5F && hypotf(shift[0], shift[1]) < kernels::kPanMaxShift ? 1.0F : 0.0F;
  }
}

cudaError_t launch_pan_global(const WarpBlendParams& params, float* out, cudaStream_t stream) {
  if (params.width < 16 || params.height < 16) return cudaMemsetAsync(out, 0, 3 * sizeof(float), stream);
  pan_global<<<1, dim3(kBlock, kBlock), 0, stream>>>(params, out);
  return cudaGetLastError();
}

namespace {

// Un point du mouvement par fil : l'instant réglé que warp_pixel calculerait à ces coordonnées exactes.
__global__ void __launch_bounds__(kPixelThreads, kHeavyBlocksPerSm)
    pose_field(WarpBlendParams p, float* out) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.window_width || y >= p.window_height) return;
  const float u = static_cast<float>(x);
  const float v = static_cast<float>(y);
  float at_uv[4];
  Exact::sample_n(motion_planes(p, p.flow), 0, u, v, at_uv);
  out[y * p.window_width + x] = pose_time_at<Exact>(p, u, v, at_uv);
}

}  // namespace

// --- Lanceurs ---

cudaError_t launch_pose_field(const WarpBlendParams& params, float* out, cudaStream_t stream) {
  pose_field<<<grid_for(params.window_width, params.window_height), dim3(kBlock, kBlock), 0, stream>>>(params,
                                                                                                       out);
  return cudaGetLastError();
}

cudaError_t launch_warp_blend_packed(const WarpBlendParams& p, cudaStream_t stream) {
  warp_blend<true, true><<<grid_for(p.width, p.height), dim3(kBlock, kBlock), 0, stream>>>(p);
  return cudaGetLastError();
}

cudaError_t launch_pack_warp_rgb(const void* src, void* dst, std::size_t pixels, cudaStream_t stream) {
  const unsigned block = 256;
  pack_rgb<<<(pixels + block - 1) / block, block, 0, stream>>>(static_cast<const __half*>(src),
                                                               static_cast<uint2*>(dst), pixels);
  return cudaGetLastError();
}

cudaError_t launch_warp_blend(const WarpBlendParams& params, cudaStream_t stream) {
  const dim3 grid = grid_for(params.width, params.height);
  if (params.cubic)
    warp_blend<true><<<grid, dim3(kBlock, kBlock), 0, stream>>>(params);
  else
    warp_blend<false><<<grid, dim3(kBlock, kBlock), 0, stream>>>(params);
  return cudaGetLastError();
}

cudaError_t launch_flow_max(const FlowMaxParams& params, cudaStream_t stream) {
  flow_max<<<grid_for(params.window_width, params.window_height), dim3(kBlock, kBlock), 0, stream>>>(params);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda
