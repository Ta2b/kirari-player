// Les paramètres de la synthèse de grain d'AV1 (section 7.18.3 de la norme), tels que le décodeur les exporte
// au lieu d'appliquer le grain (docs/grain-av1.md). Une copie simple, sans FFmpeg : la chaîne travaille sur
// l'image propre et l'affichage resynthétise le grain d'après eux.
#pragma once

#include <array>
#include <cstdint>

namespace kirari {

enum class ColorMatrix : std::uint8_t;  // core/frame.h
enum class ColorRange : std::uint8_t;

struct Av1Grain {
  // L'image décodée que le grain suppose : sa taille, sa profondeur et sa matrice YCbCr. L'affichage
  // synthétise le grain à cette taille et dans cet espace, quelle que soit la taille de l'image agrandie.
  int width = 0;
  int height = 0;
  int bit_depth = 8;
  ColorMatrix matrix{};
  ColorRange range{};
  std::uint64_t seed = 0;
  int num_y_points = 0;
  std::array<std::array<std::uint8_t, 2>, 14> y_points{};  // valeur, échelle
  bool chroma_scaling_from_luma = false;
  std::array<int, 2> num_uv_points{};  // Cb, Cr
  std::array<std::array<std::array<std::uint8_t, 2>, 10>, 2> uv_points{};
  int scaling_shift = 8;
  int ar_coeff_lag = 0;
  std::array<std::int8_t, 24> ar_coeffs_y{};
  std::array<std::array<std::int8_t, 25>, 2> ar_coeffs_uv{};
  int ar_coeff_shift = 6;
  int grain_scale_shift = 0;
  std::array<int, 2> uv_mult{};
  std::array<int, 2> uv_mult_luma{};
  std::array<int, 2> uv_offset{};
  bool overlap = false;
  bool limit_output_range = false;
  friend bool operator==(const Av1Grain&, const Av1Grain&) = default;
};

// Le grain change-t-il l'image ? Sans point d'échelle ni chroma tirée de la luma, la synthèse n'ajoute rien.
constexpr bool grain_visible(const Av1Grain& grain) {
  return grain.num_y_points > 0 || grain.chroma_scaling_from_luma || grain.num_uv_points[0] > 0 ||
         grain.num_uv_points[1] > 0;
}

}  // namespace kirari
