// Le rythme d'un plan, lu en avance par la pré-analyse (media/shot_probe.h) : combien de ses images
// apportent un dessin nouveau (anime en un, en deux, en trois), quelle part de l'image bouge, le
// grain des zones immobiles. L'Auto plan par plan (app/play/chain/plan/shot_plan.h) en tire le moteur
// d'interpolation et la stabilisation temporelle de chaque plan. Pur calcul, sans FFmpeg ni thread.
//
// La luma de la grille de l'analyse (kernels/spec/frame_stats.h, 128 × 72 points) donne, par blocs de 8 × 8
// points, la part des blocs qui changent et le grain des autres.
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace kirari::media {

// Seuils du rythme. Non mesurés : la mesure qui les règlera est décrite dans docs/auto-par-plan.md.
namespace rhythm {
inline constexpr int kBlockPoints = 8;        // côté d'un bloc, en points de la grille
inline constexpr float kMoveCodes = 6.0F;     // écart moyen |b − a| d'un bloc qui change, codes 8 bits
inline constexpr float kHeldChanged = 0.02F;  // part de blocs qui changent d'une paire sans dessin nouveau
// Un bloc noir dans les deux images (bandes noires, noir d'un fondu), luma moyenne sous ce seuil en codes 8
// bits : ni mobile ni immobile, hors des parts et du grain. Compté immobile, il diluerait d'un quart le grain
// d'une source en 2,39:1 et ferait sauter TemporalFix sur ses plans qui scintillent.
inline constexpr float kBlackCodes = 3.0F;
// Une paire forte : une grande part de l'image change.
inline constexpr float kStrongChanged = 0.35F;
}  // namespace rhythm

// Une paire d'images consécutives d'un plan.
struct RhythmPair {
  // La part des blocs dont l'écart moyen atteint kMoveCodes, les noirs exclus ; les autres sont immobiles.
  float changed = 0.0F;
  float grain = 0.0F;  // écart moyen |b − a| des blocs immobiles, codes 8 bits (grain, compression)
  friend bool operator==(const RhythmPair&, const RhythmPair&) = default;
};

// La paire (previous, luma) mesurée sur la grille : deux images de width × height lumas dans [0, 1].
// Rien si les tailles diffèrent ou sont vides. Les blocs noirs dans les deux images (kBlackCodes) ne
// comptent pas ; une paire toute noire ne change rien (changed et grain à 0).
std::optional<RhythmPair> rhythm_pair_of(std::span<const float> previous, std::span<const float> luma,
                                         int width, int height);

// Le rythme d'un plan : des moyennes de ses paires, la première exclue (elle enjambe la coupe).
struct ShotRhythm {
  std::uint32_t pairs = 0;
  std::uint32_t held = 0;    // paires sans dessin nouveau
  std::uint32_t strong = 0;  // paires fortes (sakuga, grand mouvement)
  float changed = 0.0F;      // part moyenne des blocs qui changent, paires à dessin nouveau
  float grain = 0.0F;        // grain moyen des blocs immobiles, codes 8 bits
  float still = 0.0F;        // part moyenne des blocs immobiles, toutes paires
  friend bool operator==(const ShotRhythm&, const ShotRhythm&) = default;
};

// Une paire sans dessin nouveau : presque aucun bloc ne change.
bool held_pair(const RhythmPair& pair);
bool strong_pair(const RhythmPair& pair);

// Images par dessin : 1 (anime en un), 2, 3… ; 0 sans paire. Moyenne sur le plan : pairs / (pairs − held).
float drawing_cadence(const ShotRhythm& rhythm);

// Les sommes d'un plan en cours (media/shot_cutter.h).
class RhythmTotals {
 public:
  void add(const RhythmPair& pair);
  ShotRhythm rhythm() const;
  std::uint32_t pairs() const { return pairs_; }

 private:
  std::uint32_t pairs_ = 0, held_ = 0, strong_ = 0;
  double changed_ = 0.0, grain_ = 0.0, still_ = 0.0;
};

// La luma de la grille d'une image, pour la paire suivante (media/shot_measure.cpp). Garde la précédente :
// push rend la paire (précédente, luma), rien pour la première image ou après reset (un saut).
class RhythmProbe {
 public:
  std::optional<RhythmPair> push(std::vector<float> luma, int width, int height);
  void reset() { previous_.clear(); }

 private:
  std::vector<float> previous_;
  int width_ = 0;
  int height_ = 0;
};

}  // namespace kirari::media
