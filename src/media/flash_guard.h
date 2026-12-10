// Détection des flashs dangereux pour les personnes photosensibles.
//
// Normes : UIT-R BT.1702-3 (2023) et WCAG 2.2 (critère 2.3.1), règles reprises d'EA IRIS (BSD-3), l'outil
// d'analyse libre qui sert d'arbitre (docs/flashs.md).
//
// - Un flash est une paire de variations opposées. Variation de luminance : 20 cd/m² quand l'image la plus
//   sombre est sous 160 cd/m² ; à 160 cd/m² ou plus (le HDR), un contraste de Michelson
//   (haut − bas) / (haut + bas) d'au moins 1/17, le seuil où les deux règles se rejoignent (BT.1702-3,
//   Annexe 1, note 6). Variation de rouge saturé : 20 sur l'échelle d'IRIS (media/flash_cells.h).
// - Surface : les cases qui tournent dans le même sens à 150 ms près couvrent un quart de l'écran (BT.1702),
//   ou un quart d'un champ de 10° n'importe où (WCAG : 341 × 256 points sur un écran de 1024 × 768, le tiers
//   de chaque côté). Un écran de bureau vu de près rend le second bien plus strict que le premier.
// - Fréquence : plus de trois flashs (six transitions) dans une seconde ; ou, sur cinq secondes, quatre
//   secondes au moins à deux flashs par seconde ou plus (la séquence longue de BT.1702, mesurée comme IRIS).
//
// Les luminances sont celles de la source multipliées par `gain` : le grade HDR éclaircit, et les normes
// parlent de ce que l'écran montre. Sans la règle de Michelson, un grade qui porte les deux images au-dessus
// de 160 cd/m² ferait disparaître les flashs qu'il amplifie. Le rouge ne dépend pas du gain.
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

inline constexpr double kFlashStepNits = 20.0;
inline constexpr double kFlashDarkNits = 160.0;
inline constexpr double kFlashRedStep = 20.0;
inline constexpr int kFlashesPerSecond = 3;  // au-delà, la séquence est dangereuse
// La séquence longue (IRIS, TransitionTracker) : deux flashs par seconde au moins, quatre secondes sur cinq.
inline constexpr int kFlashLongTransitions = 4;
inline constexpr std::int64_t kFlashLongWindowUs = 5'000'000;
inline constexpr std::int64_t kFlashLongBusyUs = 4'000'000;
// La séquence tient une seconde après le dernier instant dangereux.
inline constexpr std::int64_t kFlashHoldUs = 1'000'000;
inline constexpr std::int64_t kFlashTogetherUs = 150'000;  // des cases qui tournent ensemble
inline constexpr double kFlashMichelson = 1.0 / 17.0;      // au-dessus de kFlashDarkNits
inline constexpr double kFlashArea = 0.25;                 // de l'écran, ou d'un champ de 10°
inline constexpr double kFlashField = 1.0 / 3.0;           // un champ de 10°, en part de chaque côté
inline constexpr std::size_t kFlashZones = 16;             // l'analyse à l'ingestion : 4 × 4 zones

// Vrai si passer de dark à bright (cd/m²) est la moitié d'un flash, selon la luminance de l'image sombre.
constexpr bool flash_step(double dark, double bright) {
  if (dark < kFlashDarkNits) return bright - dark >= kFlashStepNits;
  return bright - dark >= kFlashMichelson * (bright + dark);
}

// Le côté d'un champ de 10° en cases, pour une grille de `cells` cases de ce côté.
constexpr int flash_field_cells(int cells) {
  const int field = static_cast<int>((cells * kFlashField) + 0.5);
  return field < 1 ? 1 : field;
}

// Vrai si les cases marquées (w × h, ligne par ligne) font la surface d'un flash : un quart de l'écran, ou un
// quart d'un champ de 10°.
bool flash_area(std::span<const std::uint8_t> marked, int w, int h);

class FlashGuard {
 public:
  // Ce que le grade fait à la lumière de la source (blanc de sortie sur blanc de la source) ; 1 sans grade.
  void set_gain(double gain) { gain_ = gain > 0.0 ? gain : 1.0; }
  double gain() const { return gain_; }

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
  struct Cell {
    double low = 0.0, high = 0.0;
    std::int64_t at_us = 0;  // l'instant de son dernier tour
    int turned = 0;          // 1 : elle vient de monter ; -1 : de descendre ; 0 : pas encore tourné
  };
  // Une sorte de flash : la luminance, ou le rouge saturé.
  struct Kind {
    std::vector<Cell> cells;
    std::deque<std::int64_t> turns;  // transitions de la dernière seconde
    // Les cinq dernières secondes, image par image : au moins kFlashLongTransitions dans la seconde, et la
    // première transition de cette seconde (le début de la séquence longue).
    struct Busy {
      std::int64_t pts_us = 0;
      bool busy = false;
      std::int64_t first_turn_us = 0;
    };
    std::deque<Busy> busy;
    int sense = 0;  // le sens de la dernière transition comptée
  };

  void feed(Kind& kind, std::int64_t pts_us, std::span<const float> values, int w, int h, bool luminance);
  bool judge(std::int64_t pts_us);
  // Vrai si cette sorte est dangereuse à pts_us ; from : le début de sa séquence.
  static bool dangerous(Kind& kind, std::int64_t pts_us, std::int64_t& from);

  Kind luminance_;
  Kind red_;
  int w_ = 0, h_ = 0;
  std::int64_t last_pts_ = INT64_MIN;
  std::int64_t limited_until_ = INT64_MIN;
  std::int64_t danger_from_ = 0;
  double gain_ = 1.0;
  bool started_ = false;
  bool missing_ = false;       // la dernière image vue est une analyse perdue
  std::vector<float> scaled_;  // les luminances fois le gain, réutilisées d'une image à l'autre
};

}  // namespace kirari::media
