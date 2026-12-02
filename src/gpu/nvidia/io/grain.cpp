// La préparation du grain AV1 sur l'hôte (grain.h) : gabarits filtrés et fonctions d'échelle, d'après la
// spécification AV1 §7.18.3 et libplacebo (src/shaders/film_grain_av1.c, licence MIT).
#include "gpu/nvidia/io/grain.h"

#include <algorithm>
#include <array>
#include <cstddef>

#include "gpu/nvidia/io/grain_table.h"

namespace kirari::gpu::cuda::grain {
namespace {

constexpr int kWidth = 82;  // gabarit de la spécification, 82 × 73
constexpr int kHeight = 73;
constexpr int kChromaWidth = 44;  // 4:2:0
constexpr int kChromaHeight = 38;
constexpr int kPad = 9;  // le gabarit gardé commence ici
constexpr int kChromaPad = 6;
constexpr int kArPad = 3;

using Buffer = std::array<std::array<int, kWidth>, kHeight>;

int random_number(int bits, std::uint16_t& state) {
  const int r = state;
  const auto bit = static_cast<std::uint16_t>(((r >> 0) ^ (r >> 1) ^ (r >> 3) ^ (r >> 12)) & 1);
  state = static_cast<std::uint16_t>((r >> 1) | (bit << 15));
  return (state >> (16 - bits)) & ((1 << bits) - 1);
}

int round2(int x, int shift) {
  return shift == 0 ? x : (x + (1 << (shift - 1))) >> shift;
}

// LumaGrain : la suite gaussienne, puis le filtre autorégressif.
void luma_grain(const FilmGrainAv1& g, int bits, int lo, int hi, Buffer& buf) {
  std::uint16_t seed = static_cast<std::uint16_t>(g.seed);
  const int shift = 12 - bits + g.grain_scale_shift;
  for (auto& row : buf)
    for (int& v : row)
      v = round2(kGaussianSequence[static_cast<std::size_t>(random_number(11, seed))], shift);
  const int lag = g.ar_coeff_lag;
  for (int y = kArPad; y < kHeight; ++y)
    for (int x = kArPad; x < kWidth - kArPad; ++x) {
      std::size_t c = 0;
      int sum = 0;
      for (int dy = -lag; dy <= 0; ++dy)
        for (int dx = -lag; dx <= lag; ++dx) {
          if (dx == 0 && dy == 0) break;
          sum += g.ar_coeffs_y[c++] * buf[static_cast<std::size_t>(y + dy)][static_cast<std::size_t>(x + dx)];
        }
      int& v = buf[static_cast<std::size_t>(y)][static_cast<std::size_t>(x)];
      v = std::clamp(v + round2(sum, g.ar_coeff_shift), lo, hi);
    }
}

// CbGrain ou CrGrain en 4:2:0 : la suite (graine décalée), le filtre, et l'apport de la luminance.
void chroma_grain(const FilmGrainAv1& g, int plane, int bits, int lo, int hi, const Buffer& luma,
                  Buffer& buf) {
  std::uint16_t seed = static_cast<std::uint16_t>(g.seed ^ (plane == 0 ? 0xb524U : 0x49d8U));
  const int shift = 12 - bits + g.grain_scale_shift;
  for (int y = 0; y < kChromaHeight; ++y)
    for (int x = 0; x < kChromaWidth; ++x)
      buf[static_cast<std::size_t>(y)][static_cast<std::size_t>(x)] =
          round2(kGaussianSequence[static_cast<std::size_t>(random_number(11, seed))], shift);
  const int lag = g.ar_coeff_lag;
  const auto& coeffs = g.ar_coeffs_uv[static_cast<std::size_t>(plane)];
  for (int y = kArPad; y < kChromaHeight; ++y)
    for (int x = kArPad; x < kChromaWidth - kArPad; ++x) {
      std::size_t c = 0;
      int sum = 0;
      for (int dy = -lag; dy <= 0; ++dy)
        for (int dx = -lag; dx <= lag; ++dx) {
          if (dx == 0 && dy == 0) {
            if (g.num_points_y == 0) break;
            const int lx = ((x - kArPad) << 1) + kArPad, ly = ((y - kArPad) << 1) + kArPad;
            int l = 0;
            for (int i = 0; i <= 1; ++i)
              for (int j = 0; j <= 1; ++j)
                l += luma[static_cast<std::size_t>(ly + i)][static_cast<std::size_t>(lx + j)];
            sum += round2(l, 2) * coeffs[c];
            break;
          }
          sum += coeffs[c++] * buf[static_cast<std::size_t>(y + dy)][static_cast<std::size_t>(x + dx)];
        }
      int& v = buf[static_cast<std::size_t>(y)][static_cast<std::size_t>(x)];
      v = std::clamp(v + round2(sum, g.ar_coeff_shift), lo, hi);
    }
}

// La fonction d'échelle, interpolée entre les points comme la spécification (§7.18.3.5), à percent %.
template <std::size_t N>
void scaling(const std::array<std::array<std::uint8_t, 2>, N>& points, int count, int percent,
             std::uint8_t (&out)[256]) {
  const auto at = [&](int i, int k) {
    return static_cast<int>(points[static_cast<std::size_t>(i)][static_cast<std::size_t>(k)]);
  };
  std::array<int, 256> lut{};
  if (count > 0) {
    for (int i = 0; i < at(0, 0); ++i) lut[static_cast<std::size_t>(i)] = at(0, 1);
    for (int i = 0; i + 1 < count; ++i) {
      const int bx = at(i, 0), by = at(i, 1), dx = at(i + 1, 0) - bx, dy = at(i + 1, 1) - by;
      if (dx <= 0) continue;
      const int delta = dy * ((0x10000 + (dx >> 1)) / dx);
      for (int x = 0; x < dx; ++x) lut[static_cast<std::size_t>(bx + x)] = by + ((x * delta + 0x8000) >> 16);
    }
    for (int i = at(count - 1, 0); i < 256; ++i) lut[static_cast<std::size_t>(i)] = at(count - 1, 1);
  }
  for (std::size_t i = 0; i < 256; ++i) out[i] = static_cast<std::uint8_t>((lut[i] * percent + 50) / 100);
}

}  // namespace

bool prepare(const FilmGrainAv1& g, int percent, int source_w, int source_h, Params& out) {
  percent = std::clamp(percent, 0, 100);
  out.has_y = g.num_points_y > 0;
  out.chroma_from_luma = g.chroma_scaling_from_luma;
  out.has_cb = g.num_points_uv[0] > 0 || g.chroma_scaling_from_luma;
  out.has_cr = g.num_points_uv[1] > 0 || g.chroma_scaling_from_luma;
  if (percent == 0 || (!out.has_y && !out.has_cb && !out.has_cr) || source_w <= 0 || source_h <= 0)
    return false;
  out.bits = std::clamp(g.bit_depth, 8, 12);
  const int center = 128 << (out.bits - 8);
  out.grain_min = -center;
  out.grain_max = (256 << (out.bits - 8)) - 1 - center;
  out.seed = static_cast<std::uint32_t>(g.seed & 0xFFFFU);
  out.source_w = source_w;
  out.source_h = source_h;
  out.scaling_shift = g.scaling_shift;
  out.overlap = g.overlap;
  Buffer luma{};
  luma_grain(g, out.bits, out.grain_min, out.grain_max, luma);
  for (int y = 0; y < kLut; ++y)
    for (int x = 0; x < kLut; ++x)
      out.grain_y[y][x] = static_cast<std::int16_t>(
          luma[static_cast<std::size_t>(y + kPad)][static_cast<std::size_t>(x + kPad)]);
  for (int c = 0; c < 2; ++c) {
    Buffer chroma{};
    chroma_grain(g, c, out.bits, out.grain_min, out.grain_max, luma, chroma);
    for (int y = 0; y < kChromaLut; ++y)
      for (int x = 0; x < kChromaLut; ++x)
        out.grain_uv[c][y][x] = static_cast<std::int16_t>(
            chroma[static_cast<std::size_t>(y + kChromaPad)][static_cast<std::size_t>(x + kChromaPad)]);
    const auto uc = static_cast<std::size_t>(c);
    out.uv_mult[c] = static_cast<float>(g.uv_mult[uc]) / 64.0F;
    out.uv_mult_luma[c] = static_cast<float>(g.uv_mult_luma[uc]) / 64.0F;
    out.uv_offset[c] = static_cast<int>(static_cast<unsigned>(g.uv_offset[uc]) << (out.bits - 8));
  }
  scaling(g.points_y, g.num_points_y, percent, out.scaling[0]);
  for (int c = 0; c < 2; ++c) {
    const auto uc = static_cast<std::size_t>(c);
    if (g.chroma_scaling_from_luma)
      scaling(g.points_y, g.num_points_y, percent, out.scaling[c + 1]);
    else
      scaling(g.points_uv[uc], g.num_points_uv[uc], percent, out.scaling[c + 1]);
  }
  return true;
}

}  // namespace kirari::gpu::cuda::grain
