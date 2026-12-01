#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <iostream>

// Adaptateurs hôte : seul le regroupement de la traversée est sous test, pas warp_lib ni le MMA.
using __half = _Float16;
using Bits = std::uint16_t;
struct uint2 {
  std::uint32_t x, y;
};
struct uint4 {
  std::uint32_t x, y, z, w;
};
struct float2 {
  float x, y;
};
constexpr int kThreads = 128, kLds = 24;
struct {
  unsigned x;
} threadIdx;
struct FusedGlueParams {
  int width, height;
};
namespace warp {
struct Axis {
  int i0 = 0;
};
struct Staged {};
}  // namespace warp

__half __float2half_rn(float v) {
  return static_cast<__half>(v);
}
float __half2float(__half v) {
  return static_cast<float>(v);
}
uint2 make_uint2(std::uint32_t x, std::uint32_t y) {
  return {x, y};
}
uint4 make_uint4(std::uint32_t x, std::uint32_t y, std::uint32_t z, std::uint32_t w) {
  return {x, y, z, w};
}
std::uint32_t half_bits(float a, float b) {
  return std::bit_cast<Bits>(__float2half_rn(a)) |
         (static_cast<std::uint32_t>(std::bit_cast<Bits>(__float2half_rn(b))) << 16);
}
float2 half_pair(std::uint32_t pair) {
  return {__half2float(std::bit_cast<__half>(static_cast<Bits>(pair))),
          __half2float(std::bit_cast<__half>(static_cast<Bits>(pair >> 16)))};
}
template <int Stride, int Width>
int smem_col(int col) {
  static_assert(Stride == 2);
  return col / 2 + (col % 2) * ((Width + 1) / 2);
}

namespace glue {
constexpr auto kTie = 1.00048828125F;
template <int K, bool Fixed>
void flow_at(const FusedGlueParams&, const warp::Staged (&)[K], int x, int y, float (&f)[4], warp::Axis& ax,
             warp::Axis& ay) {
  static_assert(K == 4 && Fixed);
  ax.i0 = x;
  ay.i0 = y;
  f[0] = kTie + static_cast<float>((x + y) % 5);
  f[1] = -0.0F;
  f[2] = static_cast<float>(x - 2 * y) * 0.03125F;
  f[3] = -kTie;
}
float z_enlarge(const warp::Staged&, int channel, const warp::Axis& ax, const warp::Axis& ay) {
  if (channel != 4) std::abort();
  return kTie + static_cast<float>((ax.i0 + ay.i0) % 7) * 0.125F;
}
template <bool Packed>
void warp_images(const FusedGlueParams&, int x, int y, const float (&f)[4], float (&v)[28]) {
  static_assert(Packed);
  // Sensible au signe de zéro, à l'ordre des composantes et à un arrondi de flot oublié.
  for (int c = 0; c < 14; ++c) {
    v[c] = c == 1 ? f[1] : f[c % 4] * 16.0F - 15.75F + (x - y + c) * 0.03125F;
  }
}
float instant(const FusedGlueParams&) {
  return 0.625F;
}
}  // namespace glue

#define __device__
#define __forceinline__ inline
#include "staged_grouped.inc"
#undef __forceinline__
#undef __device__

namespace {
struct Tile {
  static constexpr int kIR = 9, kIC = 33;
};
constexpr int kSlots = Tile::kIR * Tile::kIC;
constexpr Bits kPoison = 0x7da5;
using Storage = std::array<__half, kSlots * kLds>;
using Oracle = std::array<Bits, kSlots * kLds>;

// Oracle indépendant : vue logique row-major, puis permutation deux groupes de colonnes.
Oracle reference(const FusedGlueParams& g, int x0, int y0) {
  std::array<std::array<Bits, 4>, kSlots> f{};
  std::array<Bits, kSlots> masks{};
  const auto bits = [](float v) { return std::bit_cast<Bits>(static_cast<_Float16>(v)); };
  for (int row = 0; row < Tile::kIR; ++row) {
    for (int col = 0; col < Tile::kIC; ++col) {
      const int x = x0 + col, y = y0 + row, q = row * Tile::kIC + col;
      if (x < 0 || x >= g.width || y < 0 || y >= g.height) continue;
      // Toutes les valeurs kTie + entier arrondissent vers cet entier; -0 et -1 restent distincts.
      f[q] = {bits(1.0F + (x + y) % 5), 0x8000, bits((x - 2 * y) / 32.0F), 0xbc00};
      masks[q] = bits(1.0F + ((x + y) % 7) / 8.0F);
    }
  }
  Oracle expected;
  expected.fill(kPoison);
  for (int row = 0; row < Tile::kIR; ++row) {
    int col_slot = 0;
    for (int parity : {0, 1}) {
      for (int col = parity; col < Tile::kIC; col += 2, ++col_slot) {
        const int x = x0 + col, y = y0 + row, q = row * Tile::kIC + col;
        Bits* slot = expected.data() + (row * Tile::kIC + col_slot) * kLds;
        if (x < 0 || x >= g.width || y < 0 || y >= g.height) {
          std::fill_n(slot, 16, 0);
          continue;
        }
        for (int c = 0; c < 14; ++c) {
          const float flow = static_cast<float>(std::bit_cast<_Float16>(f[q][c % 4]));
          slot[c] = c == 1 ? 0x8000 : bits((flow * 512 + x - y + c - 504) / 32.0F);
        }
        slot[14] = 0x3900;
        slot[15] = masks[q];
        std::copy(f[q].begin(), f[q].end(), slot + 16);
      }
    }
  }
  return expected;
}

void check_tile(const FusedGlueParams& g, int x0, int y0) {
  alignas(16) Storage shared;
  shared.fill(std::bit_cast<__half>(kPoison));
  const warp::Staged sources[4]{};
  for (unsigned lane = 0; lane < kThreads; ++lane) {
    // L'ordre inverse vérifie que la candidate ne dépend d'aucun autre fil.
    threadIdx.x = kThreads - lane - 1;
    stage_motion_warp_grouped<4, Tile, true, true>(shared.data(), g, sources, x0, y0);
  }
  const auto expected = reference(g, x0, y0);
  for (std::size_t i = 0; i < shared.size(); ++i) {
    const Bits actual = std::bit_cast<Bits>(shared[i]);
    if (actual != expected[i]) {
      std::cerr << "Tuile " << x0 << ',' << y0 << ", mot " << i << ": attendu " << std::hex << expected[i]
                << ", obtenu " << actual << '\n';
      std::exit(1);
    }
  }
}
}  // namespace

int main() {
  std::size_t tiles = 0;
  constexpr FusedGlueParams shapes[]{{1, 1}, {7, 3}, {33, 9}, {64, 16}, {67, 21}, {1920, 1088}};
  for (const FusedGlueParams shape : shapes) {
    for (int y0 = -1; y0 + 1 < shape.height; y0 += 8) {
      for (int x0 = -1; x0 + 1 < shape.width; x0 += 32) {
        check_tile(shape, x0, y0);
        ++tiles;
      }
    }
  }
  std::cout << tiles << " tuiles / " << tiles * kSlots * kLds << " mots exacts\n";
}
