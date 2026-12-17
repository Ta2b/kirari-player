// Détection des flashs dangereux pour les personnes photosensibles.
//
// Règles d'EA IRIS (BSD-3), l'outil libre qui sert d'arbitre (docs/flash-limiter.md), elles-mêmes celles de
// UIT-R BT.1702 et des tests de Harding :
//
// - Une transition : la luminance moyenne de l'image varie dans un sens de 14 cd/m² au moins (les écarts de
//   même sens s'additionnent sur une seconde au plus), l'image la plus sombre sous 160 cd/m² (IRIS : 0,1 et
//   0,8 de la luminance relative, pour un blanc de 200 cd/m²). Un écart ne compte que si un quart de l'écran
//   au moins a changé. Rouge saturé : la même chose sur la moyenne du rouge, seuil 14 sur l'échelle d'IRIS
//   (media/flash_cells.h). Un flash est une paire de transitions opposées.
// - Les seuils sont 30 % sous ceux d'IRIS (20) : IRIS juge pour une télévision au blanc de 200 cd/m², un
//   écran HDR montre le blanc SDR plus haut (265 cd/m² sur un QD-OLED à 1 000 cd/m²) et ses hautes lumières
//   bien au-delà. Les éclairs de nuit de Re:Zero S4E18 (3:37) restaient à 0,09 d'écart, sous le 0,1 d'IRIS.
// - Fréquence : plus de trois flashs (six transitions) dans une seconde ; ou, sur cinq secondes, quatre
//   secondes au moins à deux flashs par seconde ou plus (la séquence longue, mesurée comme IRIS).
//
// La lumière jugée est celle de la source (le blanc SDR à 203 cd/m², les nits d'une source PQ ou HLG), comme
// IRIS : le grade amplifie un flash de la source, il n'en crée pas. La première version jugeait chaque case
// de 16 × 9 à la lumière du grade, sur un quart d'un champ de 10° (WCAG), avec un contraste de Michelson
// au-dessus de 160 cd/m² : le mouvement ordinaire de l'anime passait pour des flashs (Sintel : 490 s marquées
// sur 888, IRIS aucune). Les cases ne servent plus qu'à l'atténuation (flash_dimmer.h).
//
// Le limiteur rend une séquence dangereuse (de sa première transition à une seconde après la dernière) ;
// media/flash_dimmer.h en atténue les images.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "media/flash_cells.h"

namespace kirari::media {

inline constexpr double kFlashStepNits = 14.0;
inline constexpr double kFlashDarkNits = 160.0;
inline constexpr double kFlashRedStep = 14.0;
inline constexpr int kFlashesPerSecond = 3;  // au-delà, la séquence est dangereuse
// La séquence longue (IRIS, TransitionTracker) : deux flashs par seconde au moins, quatre secondes sur cinq.
inline constexpr int kFlashLongTransitions = 4;
inline constexpr std::int64_t kFlashLongWindowUs = 5'000'000;
inline constexpr std::int64_t kFlashLongBusyUs = 4'000'000;
// La séquence tient une seconde après le dernier instant dangereux.
inline constexpr std::int64_t kFlashHoldUs = 1'000'000;
inline constexpr double kFlashArea = 0.25;      // de l'écran qui change, pour qu'un écart compte
inline constexpr std::size_t kFlashZones = 16;  // l'analyse à l'ingestion : 4 × 4 zones

class FlashGuard {
 public:
  // L'image source à pts_us. Vrai tant que la séquence dangereuse tient.
  bool push(std::int64_t pts_us, const FlashCells& cells);
  // Les seize zones de l'analyse à l'ingestion (4 × 4, cd/m²).
  bool push(std::int64_t pts_us, std::span<const float, kFlashZones> zone_nits);
  // La même luminance partout (les essais, et une source sans zones).
  bool push(std::int64_t pts_us, double nits);

  // Une image dont l'analyse manque (A42-18) : au milieu d'une suite de variations déjà rapide (cinq
  // transitions dans la seconde : un flash caché de plus la rendrait dangereuse), elle compte pour une
  // transition, une fois par suite d'images perdues. Hors de là, rien : une seule transition suivie d'images
  // perdues (le début d'une vidéo, un GPU chargé) marquerait une image fixe.
  bool missed(std::int64_t pts_us);

  // Le début de la séquence dangereuse en cours : la première transition de la seconde (ou des cinq secondes,
  // pour une séquence longue) qui l'a déclenchée. Rien hors séquence.
  std::optional<std::int64_t> danger_from() const {
    return last_pts_ < limited_until_ ? std::optional(danger_from_) : std::nullopt;
  }
  std::int64_t limited_until() const { return limited_until_; }

  void reset();

 private:
  // Une sorte de flash : la luminance, ou le rouge saturé.
  struct Kind {
    std::vector<float> last;  // l'image d'avant, case par case
    double last_mean = 0.0;
    // Les écarts de la variation en cours, d'un même sens, sur une seconde au plus, et leur somme.
    std::deque<std::pair<std::int64_t, double>> run;
    double run_sum = 0.0;
    std::deque<std::int64_t> turns;  // transitions de la dernière seconde
    // Les cinq dernières secondes, image par image : au moins kFlashLongTransitions dans la seconde, et la
    // première transition de cette seconde (le début de la séquence longue).
    struct Busy {
      std::int64_t pts_us = 0;
      bool busy = false;
      std::int64_t first_turn_us = 0;
    };
    std::deque<Busy> busy;
  };

  static void feed(Kind& kind, std::int64_t pts_us, std::span<const float> values, bool luminance);
  bool judge(std::int64_t pts_us);
  // Vrai si cette sorte est dangereuse à pts_us ; from : le début de sa séquence.
  static bool dangerous(Kind& kind, std::int64_t pts_us, std::int64_t& from);

  Kind luminance_;
  Kind red_;
  int w_ = 0, h_ = 0;
  std::int64_t last_pts_ = INT64_MIN;
  std::int64_t limited_until_ = INT64_MIN;
  std::int64_t danger_from_ = 0;
  bool started_ = false;
  bool missing_ = false;  // la dernière image vue est une analyse perdue
};

}  // namespace kirari::media
