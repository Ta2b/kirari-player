#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace micro {

using Word = std::uint16_t;
using Words = std::vector<Word>;
constexpr Word kPoison = 0x7e00;
constexpr int kIn = 32, kOut = 16, kTaps = 9, kY = 56, kFlow = 4;
constexpr std::array kScales{8, 8, 4, 2};

inline Word bits(double v) {
  return std::bit_cast<Word>(static_cast<_Float16>(v));
}
inline double value(Word v) {
  return static_cast<double>(std::bit_cast<_Float16>(v));
}
inline double round16(double v) {
  return value(bits(v));
}
inline int ceildiv(int v, int d) {
  return (v + d - 1) / d;
}

struct Plane {
  int w, h;
  Words data;
};

struct Result {
  Words flow, conv;
};

// L'oracle travaille sur Z logique ; seul l'emballage d'entrée le transpose en Y CRD.
inline double relay(int j, int c, int x, int y) {
  if (c < 4) {
    const int pos = ((j + c) % 2 == 0) ? x : y;
    const int sign = (c == 0 || c == 3) ? 1 : -1;
    return sign * (1 + (3 * pos + 7 * c + 2 * j) % 7) / 64.0;
  }
  return ((11 * x + 7 * y + 5 * c + j) % 17 - 8) / 32.0;
}

inline double image(int c, int x, int y) {
  return (1 + (13 * x + 3 * y + 7 * c + 5 * ((x ^ y) & 7)) % 47) / 64.0;
}

// Quadrilatère en double, produit des deux poids par coin. Les données de cette sonde rendent
// tous les calculs de voisinage dyadiques et exactement représentables en float avant le cast FP16.
template <class Sample>
double bilinear(int w, int h, double x, double y, Sample sample) {
  x = std::clamp(x, 0.0, static_cast<double>(w - 1));
  y = std::clamp(y, 0.0, static_cast<double>(h - 1));
  const int ix = static_cast<int>(x), iy = static_cast<int>(y);
  const double a = x - ix, b = y - iy;
  double out = 0.0;
  for (int dy = 0; dy < 2; ++dy)
    for (int dx = 0; dx < 2; ++dx)
      out += sample(std::min(ix + dx, w - 1), std::min(iy + dy, h - 1)) * (dx != 0 ? a : 1.0 - a) *
             (dy != 0 ? b : 1.0 - b);
  if (static_cast<double>(static_cast<float>(out)) != out)
    throw std::runtime_error("une fixture ne respecte plus le contrat dyadique");
  return round16(out);
}

struct Fixture {
  int w, h, ow, oh;
  int bank;  // 0/1 : tranche observée, -1 : poids denses pour la comparaison A/B.
  bool activation;
  Words rgb_t, ea, eb, weights;
  std::array<Plane, 4> source{};
  std::array<float, kOut> bias{}, slope{};
  Result expected;

  Fixture(int width, int height, int weight_bank, bool with_activation, bool make_expected = true)
      : w(width),
        h(height),
        ow(ceildiv(w, 2)),
        oh(ceildiv(h, 2)),
        bank(weight_bank),
        activation(with_activation),
        rgb_t(11 * w * h, kPoison),
        ea(w * h * 4),
        eb(w * h * 4),
        weights(kOut * kTaps * kIn) {
    constexpr double instant = 0.375;
    const int pixels = w * h;
    rgb_t[6 * pixels] = bits(instant);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const int p = y * w + x;
        for (int c = 0; c < 6; ++c) rgb_t[c * pixels + p] = bits(image(c, x, y));
        for (int c = 0; c < 4; ++c) {
          ea[4 * p + c] = bits(image(6 + c, x, y));
          eb[4 * p + c] = bits(image(10 + c, x, y));
        }
      }
    for (int j = 0; j < 4; ++j) {
      const int sc = kScales[j];
      auto& s = source[j];
      s.w = ceildiv(w, 2 * sc);
      s.h = ceildiv(h, 2 * sc);
      s.data.assign(s.w * s.h * kY, kPoison);
      for (int y = 0; y < s.h; ++y)
        for (int x = 0; x < s.w; ++x)
          for (int c = 0; c < (j == 3 ? 13 : 4); ++c)
            for (int dy = 0; dy < 2; ++dy)
              for (int dx = 0; dx < 2; ++dx)
                s.data[(y * s.w + x) * kY + 4 * c + 2 * dy + dx] = bits(relay(j, c, 2 * x + dx, 2 * y + dy));
    }

    for (int o = 0; o < kOut; ++o) {
      bias[o] = static_cast<float>(2 * (o % 5) - 3) / 32.0F;
      slope[o] = static_cast<float>(1 + o % 4) / 8.0F;
      if (bank < 0) {
        for (int tap = 0; tap < kTaps; ++tap)
          for (int c = 0; c < 28; ++c)
            weights[weight_at(o, tap, c)] = bits(((11 * c + 7 * tap + 3 * o) % 9 - 4) / 64.0);
      } else {
        // Un seul produit non nul par sortie, exactement représentable en FP16 : aucune hypothèse
        // sur l'ordre ni le mode d'arrondi du MMA. Les deux banques balayent les 32 canaux et les neuf
        // prises.
        weights[weight_at(o, (o + 2 * bank) % 9, 16 * bank + o)] = bits(o % 2 == 0 ? 1.0 : -1.0);
      }
    }

    if (!make_expected) return;
    std::vector<std::array<double, kIn>> xref(pixels);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        auto& xpoint = xref[y * w + x];
        const auto coarse = [&](int j, int c) {
          const auto sc = kScales[j];
          return bilinear(2 * source[j].w, 2 * source[j].h, (x + 0.5) / sc - 0.5, (y + 0.5) / sc - 0.5,
                          [=](int z, int t) { return relay(j, c, z, t); });
        };
        for (int c = 0; c < kFlow; ++c) {
          double f = kScales[0] * coarse(0, c);
          for (int j = 1; j < 4; ++j) f = round16(f + kScales[j] * coarse(j, c));
          expected.flow.push_back(bits(f));
          xpoint[24 + c] = f;
        }
        for (int c = 0; c < 14; ++c) {
          const int side = (c >= 3 && c < 6) || c >= 10 ? 1 : 0;
          xpoint[c] = bilinear(w, h, x + xpoint[24 + 2 * side], y + xpoint[25 + 2 * side],
                               [=](int z, int t) { return image(c, z, t); });
        }
        xpoint[14] = instant;
        for (int c = 15; c < 24; ++c) xpoint[c] = coarse(3, c - 11);
      }

    if (bank >= 0)
      for (int y = 0; y < oh; ++y)
        for (int x = 0; x < ow; ++x)
          for (int o = 0; o < kOut; ++o) {
            const int tap = (o + 2 * bank) % 9, c = 16 * bank + o;
            const int ix = 2 * x + tap % 3 - 1, iy = 2 * y + tap / 3 - 1;
            const double xval = (ix < 0 || ix >= w || iy < 0 || iy >= h) ? 0.0 : xref[iy * w + ix][c];
            const double accum = xval * (o % 2 == 0 ? 1.0 : -1.0);
            if (accum != 0 && (bits(accum) & 0x7c00) == 0)
              throw std::runtime_error("une fixture soumet un produit MMA subnormal");
            double out = round16(accum + bias[o]);
            if (activation && out < 0) out *= slope[o];
            expected.conv.push_back(bits(out));
          }
  }

  static int weight_at(int o, int tap, int c) { return (o * kTaps + tap) * kIn + c; }
};

}  // namespace micro
