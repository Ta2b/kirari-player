// Contrat d'entrée de RIFE : remplissage mod-64 centré, valeurs du bord, couches constantes,
// et recadrage inverse de la sortie.
//
// CE QUE FAIT LE LECTEUR (C50-03). RIFE reçoit le RGB déjà ingéré par la chaîne (la conversion de la source,
// sa matrice, sa plage et sa chroma sont celles de l'ingestion, pas de RIFE) : rife_frames.comp et rife_input
// (CUDA) posent a et b dans la fenêtre de rife_geometry, et le bord vaut 0 en RGB (le noir de la chaîne,
// kStudioBlack de gpu/vulkan/backend/io/slice.cpp), quelle que soit la plage de la source. La sortie
// n'est pas reconvertie en YUV : rife_crop sur le RGB. Les constantes de grille (plans 7 à 10) et l'instant
// (plan 6) sont ci-dessous.
//
// CE QUI N'EST PLUS QUE DE LA RÉFÉRENCE. La conversion YUV propre à RIFE (rife_pad_luma, rife_pad_chroma,
// kRifeMatrix, kRifeChromaFilter, kRifeSiting : bords en noir studio YUV, BT.709 forcé, chroma bilinéaire)
// décrit le port d'origine, animejanai-inference-rtx. Le lecteur ne la suit plus ; elle ne sert qu'aux
// tests de ref/rife.h, d'où des goldens qui peuvent rester verts sans rien dire du lecteur : ne pas s'en
// servir pour juger le comportement réel.
//
// Repris de animejanai-inference-rtx@118c272 :
//   src/aji_trt.cpp:1294-1385 (setup_rife : taille remplie, bords centrés pairs, 11 couches),
//   src/aji_trt.cpp:3700-3830 (bords noir studio, BT.709, chroma bilinéaire, siting gauche),
//   src/kernels.cu:629-644 (k_rife_consts : grille et multiplicateurs).
// Tests : tests/unit/kernels/rife_test.cpp.
#pragma once

#include <cstdint>

#include "kernels/spec/fp_off_begin.h"  // IWYU pragma: keep
#include "kernels/spec/resample.h"

namespace kirari::kernels {

// RIFE travaille sur des dimensions multiples de 64. 4.25 lite en demande 128 (vsmlrt.py,
// tilesize_requirement) : son premier bloc travaille au 1/32 de l'image, puis deux convolutions de
// pas 2 ; à 1088 lignes, son graphe ne tombe pas juste (TensorRT le refusait). Toute taille remplie est un
// multiple de 64.
inline constexpr int kRifeAlign = 64;
inline constexpr int kRifeAlignLite = 128;

// La fenêtre de l'image dans les tenseurs remplis.
struct RifeGeometry {
  int width = 0;  // image source
  int height = 0;
  int padded_width = 0;  // arrondi au multiple supérieur (64, ou 128 pour 4.25 lite)
  int padded_height = 0;
  int left = 0;  // bord gauche : moitié du remplissage, arrondie au pair inférieur
  int top = 0;
};

// La fenêtre d'une image w × h dans un tenseur rempli pw × ph : left = ((pw − w) / 2) & ~1,
// centré comme AddBorders, mais pair pour garder la chroma 4:2:0 alignée. Le reste du remplissage
// va à droite et en bas. Les backends la lisent sur les tenseurs qu'on leur donne.
constexpr RifeGeometry rife_window(int width, int height, int padded_width, int padded_height) {
  return {.width = width,
          .height = height,
          .padded_width = padded_width,
          .padded_height = padded_height,
          .left = ((padded_width - width) / 2) & ~1,
          .top = ((padded_height - height) / 2) & ~1};
}

// pw = ceil(w / align) × align, align = kRifeAlign ou kRifeAlignLite selon le modèle.
constexpr RifeGeometry rife_geometry(int width, int height, int align = kRifeAlign) {
  return rife_window(width, height, (width + align - 1) / align * align,
                     (height + align - 1) / align * align);
}

// Un tenseur pw × ph peut recevoir l'image w × h : multiples de 64, au moins aussi grands.
constexpr bool rife_fits(int width, int height, int padded_width, int padded_height) {
  return width > 0 && height > 0 && padded_width >= width && padded_height >= height &&
         padded_width % kRifeAlign == 0 && padded_height % kRifeAlign == 0;
}

// Port d'origine, tests seulement : les bords sont noir studio en YUV, quelle que soit la plage : Y = 16 et
// Cb = Cr = 128 niveaux 8 bits (std.AddBorders). En plage pleine, ce noir vaut donc 16/255 après la matrice.
// Le lecteur remplit le RGB ingéré avec 0.
constexpr std::uint16_t rife_pad_luma(Format f) {
  return static_cast<std::uint16_t>(16U * level_unit(f));
}

constexpr std::uint16_t rife_pad_chroma(Format f) {
  return static_cast<std::uint16_t>(128U * level_unit(f));
}

// Port d'origine, tests seulement : conversion propre à RIFE, celle de rife_cuda.py : matrice BT.709 quelle
// que soit la source, chroma 4:2:0 bilinéaire en siting gauche, à l'entrée comme à la sortie.
inline constexpr Matrix kRifeMatrix = Matrix::Bt709;
inline constexpr Filter kRifeChromaFilter = Filter::Bilinear;
inline constexpr Siting kRifeSiting = Siting::Left;

// Entrée v1 de RIFE (vsmlrt get_rife_input) : 11 plans pw × ph, en fp16.
//   0-2 : image a en RGB, 3-5 : image b, 6 : instant t,
//   7 : grille X = 2x / (pw − 1) − 1, 8 : grille Y = 2y / (ph − 1) − 1,
//   9 : 2 / (pw − 1), 10 : 2 / (ph − 1).
inline constexpr int kRifeInputChannels = 11;
// Entrée v2 (dossier rife_v2 de vs-mlrt) : les plans 0 à 6 seuls, la grille est calculée dans le
// graphe.
inline constexpr int kRifeV2InputChannels = 7;
constexpr bool is_rife_input_planes(std::int64_t planes) {
  return planes == kRifeInputChannels || planes == kRifeV2InputChannels;
}
inline constexpr int kRifeChannelA = 0;
inline constexpr int kRifeChannelB = 3;
inline constexpr int kRifeChannelTime = 6;
inline constexpr int kRifeChannelMeshX = 7;
inline constexpr int kRifeChannelMeshY = 8;
inline constexpr int kRifeChannelStepX = 9;
inline constexpr int kRifeChannelStepY = 10;

constexpr float rife_mesh(int i, int n) {
  return 2.0F * static_cast<float>(i) / static_cast<float>(n - 1) - 1.0F;
}

constexpr float rife_mesh_step(int n) {
  return 2.0F / static_cast<float>(n - 1);
}

// Sortie : RGB rempli → YUV rempli (même conversion qu'à l'entrée), puis recadrage de la
// fenêtre (left, top, width, height).

}  // namespace kirari::kernels

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
