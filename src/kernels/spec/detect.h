// Contrat des décisions temporelles : coupe de scène avant RIFE, et dessins tenus.
//
// Repris de animejanai-inference-rtx@118c272 :
//   src/kernels.cu:698-743 (k_scd_diff : métrique de misc.SCDetect),
//   src/aji_trt.cpp:3729-3829 (somme sur la luma non remplie, divisée par l'aire remplie),
//   src/kernels.cu:923-959 (k_block_diff : pire bloc 32 × 32),
//   src/aji_trt.cpp:3530-3531 (comparaison entière au seuil).
// Le seuil de dessin tenu vient du plan : 0,70 niveau 8 bits ; 0,40 (défaut du fork) tombe dans
// le bruit de compression. Tests : tests/unit/kernels/detect_test.cpp.
#pragma once

#include <cstdint>

#include "kernels/spec/color.h"
#include "kernels/spec/fp_off_begin.h"  // IWYU pragma: keep
#include "kernels/spec/rife.h"

namespace kirari::kernels {

// Coupe de scène. Pour chaque pixel de luma de la source (non remplie) :
//   d = |a − b| × (1 / crête), a et b en float, crête = max_code du format (255 en 8 bits,
//   65472 en P010, 65535 en 16 bits, 1023 en 10 bits poids faible) ;
//   score = Σ d / (w × h) : l'aire de la source. Diviser par l'aire remplie de RIFE (arrondie à 64) haussait
//   le seuil effectif selon la taille : 0,1209 en 1080p, 0,1280 en 720p, 0,1365 sur un DVD (Q6) ;
//   coupe si score > 0,1191, strictement : le 0,120 d'avant sur l'aire remplie en 1080p (1920 × 1088), qui
//   reste identique. 0,150 manquait des coupes franches (0,123 à 0,145, rife_plan.h) ; la lecture rapporte en
//   plus le score à la zone hors bandes noires (P3.32).
inline constexpr double kSceneCutThreshold = 0.1191;

constexpr float scene_norm(Format f) {
  return 1.0F / static_cast<float>(max_code(f));
}

constexpr bool is_scene_cut(double score) {
  return score > kSceneCutThreshold;
}

// Dessins tenus. Blocs 16 × 16 de la luma depuis (0, 0), tronqués aux bords :
//   s = Σ |a − b| en entiers, n = pixels du bloc ;
//   écart = tronque(s × (256 / unité) / n), en 1/256 de niveau 8 bits (unité = level_unit) ;
//   pire = max des écarts ; tenu si pire × 100 ≤ seuil × 256, seuil en centièmes de niveau.
// 16 et non 32 (P3.23) : en 32 × 32, un clignement lointain ou un chiffre qui change se diluait sous le
// seuil.
inline constexpr int kHeldBlock = 16;
inline constexpr std::uint32_t kHeldThreshold = 70;   // 0,70 niveau 8 bits
inline constexpr std::uint32_t kHeldNoiseFloor = 40;  // 0,40 : dans le bruit, jamais par défaut

constexpr std::uint32_t held_scale(Format f) {
  return 256U / level_unit(f);
}

constexpr bool is_held(std::uint32_t worst_block, std::uint32_t threshold = kHeldThreshold) {
  return std::uint64_t{worst_block} * 100U <= std::uint64_t{threshold} * 256U;
}

// La mesure que le lecteur fait réellement (C50-01). Il ne compare pas les codes YUV ci-dessus mais le RGB
// qu'il a ingéré (rgb_pair_diff.comp côté Vulkan, pair_diff côté CUDA) :
//   Y  = kr R + (1 − kr − kb) G + kb B en float, aux coefficients de la source (BT.709 en repli Vulkan) ;
//   s  = Σ |Ya − Yb| sur un bloc 16 × 16 tronqué aux bords, réduit en float ;
//   total = Σ des s des blocs, en double sur l'hôte ;
//   score de coupe = total × (niveaux / 255) / (w × h) ;
//   pire bloc = max des tronque(s / n × niveaux × 256), n = pixels du bloc ;
// niveaux = pair_levels(plage de la source) : le RGB ingéré garde l'échelle de la plage de la source, qu'un
// pas de 219 (limitée) ou de 255 (pleine) ramène en niveaux 8 bits. Prendre 219 en plage pleine donnait un
// score 14,1 % trop bas (0,168 au lieu de 0,196) et un pire bloc de même. Les seuils ci-dessus s'appliquent
// à ces valeurs. Référence : ref::pair_scores ; tests : tests/unit/kernels/detect_test.cpp,
// tests/unit/vk_compute/detect_test.cpp.
constexpr float pair_levels(Range range) {
  return range == Range::Full ? 255.0F : 219.0F;
}

constexpr double pair_scene_score(double total, float levels, double area) {
  return total * (static_cast<double>(levels) / 255.0) / area;
}

}  // namespace kirari::kernels

#include "kernels/spec/fp_off_end.h"  // IWYU pragma: keep
