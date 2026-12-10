// Les cases du limiteur de flashs (media/flash_guard.h, media/flash_dimmer.h) : l'image en une grille de
// cases, chacune avec sa luminance en cd/m² à l'écran et sa part de rouge saturé.
//
// La pré-analyse (media/shot_measure.cpp) en tire kFlashCellsW × kFlashCellsH des points de la grille de
// l'analyse (kernels/spec/frame_stats.h : 128 × 72, soit 8 × 8 points par case), la lumière moyennée en
// lumière et non en code (un code moyen sous-estime une case à moitié blanche). L'analyse à l'ingestion n'a
// que ses seize zones (shot_cutter.h, zone_nits_of) : 4 × 4 cases, sans rouge.
//
// Rouge saturé : la règle de travail du WCAG 2.2 (critère 2.3.1) et d'EA IRIS (BSD-3), sur les canaux
// encodés : un point dont R / (R + V + B) ≥ 0,8 vaut (R − V − B) × 320, les autres 0 ; une variation de 20
// compte. La case garde la moyenne de ses points.
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "kernels/spec/frame_stats.h"

namespace kirari::media {

inline constexpr int kFlashCellsW = 16;
inline constexpr int kFlashCellsH = 9;
inline constexpr std::size_t kFlashCellsMax = static_cast<std::size_t>(kFlashCellsW) * kFlashCellsH;
inline constexpr float kRedRatio = 0.8F;    // R / (R + V + B) d'un rouge saturé
inline constexpr float kRedScale = 320.0F;  // (R − V − B) × 320, l'échelle d'IRIS

struct FlashCells {
  int w = 0;
  int h = 0;
  std::vector<float> nits;  // w × h, ligne par ligne : luminance de la source, en cd/m²
  std::vector<float> red;   // w × h, ou vide : pas de mesure du rouge
  bool empty() const {
    return w <= 0 || h <= 0 || nits.size() != static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
  }
  bool has_red() const { return !empty() && red.size() == nits.size(); }
};

// La part de rouge saturé d'un point encodé (R'V'B' de 0 à 1).
constexpr float red_saturation(float r, float g, float b) {
  const float sum = r + g + b;
  if (sum <= 0.0F || r < kRedRatio * sum) return 0.0F;
  const float red = (r - g - b) * kRedScale;
  return red > 0.0F ? red : 0.0F;
}

// Les cases de la pré-analyse, des points de la grille de l'analyse en R'V'B' (trois plans de
// frame_stats::kGridW × kGridH), transfer comme ceux de la source. SDR : la luminance relative d'IRIS fois le
// blanc SDR. PQ et HLG : apl_nits, la luminance moyenne mesurée de l'image, à laquelle la forme des cases est
// ramenée, comme pour les zones (zone_nits_of).
FlashCells flash_cells_of(std::span<const float> r, std::span<const float> g, std::span<const float> b,
                          kernels::FrameTransfer transfer, float apl_nits);

// Des cases de n'importe quelle grille, toutes à la même luminance, sans rouge (les essais).
FlashCells flat_cells(int w, int h, float nits);

}  // namespace kirari::media
