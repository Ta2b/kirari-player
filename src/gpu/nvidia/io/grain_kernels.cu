// Le grain AV1 ajouté à un emplacement de l'anneau (grain_kernels.h) : un bloc CUDA par bloc de 32 × 32 de la
// source, qui en tire les décalages (le premier fil), puis chaque pixel de l'emplacement dont la position à
// la taille de la source tombe dans ce bloc : RGB vers YCbCr BT.709 à niveaux réduits, grain de luminance
// puis de chroma 4:2:0 (avec le recouvrement des bords de blocs), retour en RGB. Logique de libplacebo
// (src/shaders/film_grain_av1.c, licence MIT) et de la spécification AV1 §7.18.3.
#include <cstdint>

#include "gpu/nvidia/io/grain_kernels.h"
#include "gpu/nvidia/io/pixel_kernels.cuh"

namespace kirari::gpu::cuda::grain {
namespace {

__device__ int random_number(int bits, std::uint32_t& state) {
  const std::uint32_t r = state;
  const std::uint32_t bit = ((r >> 0U) ^ (r >> 1U) ^ (r >> 3U) ^ (r >> 12U)) & 1U;
  state = ((r >> 1U) | (bit << 15U)) & 0xFFFFU;
  return static_cast<int>((state >> (16 - bits)) & ((1U << static_cast<unsigned>(bits)) - 1U));
}

// La valeur aléatoire du bloc (col, row) : la suite de la ligne, tirée col + 1 fois.
__device__ std::uint32_t block_value(std::uint32_t seed, int row, int col) {
  std::uint32_t state = seed & 0xFFFFU;
  state ^= static_cast<std::uint32_t>(((row * 37 + 178) & 0xFF) << 8);
  state ^= static_cast<std::uint32_t>((row * 173 + 105) & 0xFF);
  int v = 0;
  for (int x = 0; x <= col; ++x) v = random_number(8, state);
  return static_cast<std::uint32_t>(v);
}

enum Off : int { kN = 0, kL = 8, kT = 16, kTL = 24 };

// Le grain du gabarit au décalage off du bloc, au pixel local (lx, ly) du bloc ; chroma : 4:2:0.
template <bool Chroma>
__device__ float sample(const Params& p, int plane, std::uint32_t data, int off, int lx, int ly) {
  const int mult = Chroma ? 1 : 2, size = Chroma ? kBlock / 2 : kBlock;
  const int dx = (off == kL || off == kTL) ? 1 : 0, dy = (off == kT || off == kTL) ? 1 : 0;
  const int ox = mult * static_cast<int>((data >> (off + 4)) & 0xFU);
  const int oy = mult * static_cast<int>((data >> off) & 0xFU);
  const int x = ox + lx + size * dx, y = oy + ly + size * dy;
  return Chroma ? static_cast<float>(p.grain_uv[plane][y][x]) : static_cast<float>(p.grain_y[y][x]);
}

// Le grain d'un plan au pixel local, recouvrement des bords compris (borné comme la spécification).
template <bool Chroma>
__device__ float grain_at(const Params& p, int plane, std::uint32_t data, int lx, int ly, int bx, int by) {
  float g = sample<Chroma>(p, plane, data, kN, lx, ly);
  if (!p.overlap) return g;
  const int edge = Chroma ? 1 : 2;
  const float w0 = Chroma ? 23.0F / 32.0F : 27.0F / 32.0F, w1 = Chroma ? 22.0F / 32.0F : 17.0F / 32.0F;
  if (bx > 0 && lx < edge) {
    const float a = lx == 1 ? w1 : w0, b = lx == 1 ? w0 : w1;
    g = a * sample<Chroma>(p, plane, data, kL, lx, ly) + b * g;
  }
  if (by > 0 && ly < edge) {
    float top;
    if (bx > 0 && lx < edge) {
      const float a = lx == 1 ? w1 : w0, b = lx == 1 ? w0 : w1;
      top = a * sample<Chroma>(p, plane, data, kTL, lx, ly) + b * sample<Chroma>(p, plane, data, kT, lx, ly);
    } else {
      top = sample<Chroma>(p, plane, data, kT, lx, ly);
    }
    const float a = ly == 1 ? w1 : w0, b = ly == 1 ? w0 : w1;
    g = a * top + b * g;
  }
  return fminf(fmaxf(g, static_cast<float>(p.grain_min)), static_cast<float>(p.grain_max));
}

// La fonction d'échelle du plan à la valeur v ∈ [0, 1], interpolée entre ses 256 points.
__device__ float scale_at(const Params& p, int plane, float v) {
  const float x = fminf(fmaxf(v, 0.0F), 1.0F) * 255.0F;
  const int i = static_cast<int>(x);
  const int j = i < 255 ? i + 1 : 255;
  const float f = x - static_cast<float>(i);
  return (static_cast<float>(p.scaling[plane][i]) * (1.0F - f) +
          static_cast<float>(p.scaling[plane][j]) * f) /
         static_cast<float>(1 << p.scaling_shift);
}

__device__ void load_rgb(const RingSurface& s, int x, int y, float& r, float& g, float& b) {
  if (s.packing == RingPacking::Rgb10a2) {
    std::uint32_t v = 0;
    surf2Dread(&v, s.object, x * static_cast<int>(sizeof(std::uint32_t)), y);
    r = static_cast<float>(v & 1023U) / 1023.0F;
    g = static_cast<float>((v >> 10U) & 1023U) / 1023.0F;
    b = static_cast<float>((v >> 20U) & 1023U) / 1023.0F;
    return;
  }
  ushort4 v;
  surf2Dread(&v, s.object, x * static_cast<int>(sizeof(ushort4)), y);
  r = static_cast<float>(v.x) / 65535.0F;
  g = static_cast<float>(v.y) / 65535.0F;
  b = static_cast<float>(v.z) / 65535.0F;
}

__global__ void grain_kernel(const __grid_constant__ Params p, RingSurface s, int width, int height) {
  __shared__ std::uint32_t data;
  const int bx = static_cast<int>(blockIdx.x), by = static_cast<int>(blockIdx.y);
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    const std::uint32_t n = block_value(p.seed, by, bx);
    const std::uint32_t l = bx > 0 ? block_value(p.seed, by, bx - 1) : 0U;
    const std::uint32_t t = by > 0 ? block_value(p.seed, by - 1, bx) : 0U;
    const std::uint32_t tl = bx > 0 && by > 0 ? block_value(p.seed, by - 1, bx - 1) : 0U;
    data = (tl << kTL) | (t << kT) | (l << kL) | (n << kN);
  }
  __syncthreads();
  // Les pixels de l'emplacement dont la position à la taille de la source tombe dans ce bloc.
  const auto first = [](int src, int out, int at) {  // plus petit o tel que o · src / out ≥ at
    return static_cast<int>((static_cast<long long>(at) * out + src - 1) / src);
  };
  const int x0 = first(p.source_w, width, bx * kBlock),
            x1 = min(width, first(p.source_w, width, (bx + 1) * kBlock));
  const int y0 = first(p.source_h, height, by * kBlock),
            y1 = min(height, first(p.source_h, height, (by + 1) * kBlock));
  const float gscale = 1.0F / static_cast<float>((1 << p.bits) - 1);
  for (int y = y0 + static_cast<int>(threadIdx.y); y < y1; y += static_cast<int>(blockDim.y))
    for (int x = x0 + static_cast<int>(threadIdx.x); x < x1; x += static_cast<int>(blockDim.x)) {
      const int sx = static_cast<int>(static_cast<long long>(x) * p.source_w / width);
      const int sy = static_cast<int>(static_cast<long long>(y) * p.source_h / height);
      const int lx = sx - bx * kBlock, ly = sy - by * kBlock;
      float r, g, b;
      load_rgb(s, x, y, r, g, b);
      // BT.709, niveaux réduits : les valeurs que la fonction d'échelle de l'encodeur a vues.
      const float yf = 0.2126F * r + 0.7152F * g + 0.0722F * b;
      float Y = 16.0F / 255.0F + yf * (219.0F / 255.0F);
      float cb = 128.0F / 255.0F + (b - yf) / 1.8556F * (224.0F / 255.0F);
      float cr = 128.0F / 255.0F + (r - yf) / 1.5748F * (224.0F / 255.0F);
      const float luma = Y;
      if (p.has_y) Y += scale_at(p, 0, luma) * grain_at<false>(p, 0, data, lx, ly, bx, by) * gscale;
      const int cx = lx >> 1, cy = ly >> 1;
      for (int c = 0; c < 2; ++c) {
        if (c == 0 ? !p.has_cb : !p.has_cr) continue;
        float& C = c == 0 ? cb : cr;
        float v = luma;
        if (!p.chroma_from_luma)
          v = p.uv_mult_luma[c] * luma + p.uv_mult[c] * C + static_cast<float>(p.uv_offset[c]) * gscale;
        C += scale_at(p, c + 1, v) * grain_at<true>(p, c, data, cx, cy, bx, by) * gscale;
      }
      Y = fminf(fmaxf(Y, 0.0F), 1.0F);
      const float ys = (Y - 16.0F / 255.0F) * (255.0F / 219.0F);
      const float pb = (cb - 128.0F / 255.0F) * (255.0F / 224.0F) * 1.8556F;
      const float pr = (cr - 128.0F / 255.0F) * (255.0F / 224.0F) * 1.5748F;
      const float nr = ys + pr, nb = ys + pb;
      const float ng = (ys - 0.2126F * nr - 0.0722F * nb) / 0.7152F;
      store_ring(s, x, y, nr, ng, nb);
    }
}

}  // namespace

cudaError_t launch_grain(const Params& params, RingSurface surface, int width, int height,
                         cudaStream_t stream) {
  if (params.source_w <= 0 || params.source_h <= 0 || width <= 0 || height <= 0) return cudaSuccess;
  const dim3 grid(static_cast<unsigned>((params.source_w + kBlock - 1) / kBlock),
                  static_cast<unsigned>((params.source_h + kBlock - 1) / kBlock));
  grain_kernel<<<grid, dim3(32, 8), 0, stream>>>(params, surface, width, height);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda::grain
