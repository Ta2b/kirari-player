// La politique de la réserve (ADR 0017 §9, docs/interpolation.md) : le cran de TemporalFix et SPAN selon les
// secondes d'images prêtes devant l'affichage. Référence : l'adaptation par le tampon de BBA (Huang et al.,
// SIGCOMM), une réserve minimale où l'on ne prend plus de risque, puis un cran choisi par le temps que la
// réserve tiendrait.
//
// Règles pures, sans horloge ni GPU : la réserve donne son état, la politique rend un cran, du plus léger (0)
// au plus lourd. Le cran ne change qu'à une coupe de plan, pour que la netteté ne bouge pas au milieu d'un
// plan ; seule exception, la réserve sous son minimum, où une image perdue se verrait plus qu'un changement
// de netteté.
#pragma once

#include <optional>
#include <span>

namespace kirari::app::play {

// Les seuils, en secondes de vidéo. Déduits de la simulation sur quatre épisodes (docs/interpolation.md), pas
// mesurés en lecture : un plan d'anime dure de 2 à 6 s, d'où la tenue d'un plan entier avant de monter.
struct ReservePolicy {
  double reservoir_s = 1.0;  // en dessous, on descend tout de suite, même au milieu d'un plan
  double stay_s = 4.0;       // un cran se garde s'il laisse au moins ce temps avant le minimum
  double rise_s = 8.0;       // un cran ne se prend que s'il en laisse au moins ce temps (hystérésis)
};

// Le plan qui s'ouvre, tel que la pré-analyse l'a lu en avance (media/shot_rhythm.h).
struct ShotAhead {
  double length_s = 0.0;    // sa durée
  double held_share = 0.0;  // la part de ses paires sans dessin nouveau
};

struct ReserveState {
  double ahead_s = 0.0;  // images prêtes devant l'affichage, en secondes de vidéo
  bool at_cut = false;   // l'image suivante ouvre un plan
  // Connu, le plan ne demande au cran que de tenir sa propre durée, à sa propre part de dessins tenus : le
  // cran se rechoisit à la coupe suivante. Inconnu, la moyenne récente et les seuils stay_s et rise_s.
  std::optional<ShotAhead> shot;
};

struct ReserveCosts {
  std::span<const double>
      new_frame_ms;              // coût mesuré d'une image nouvelle, par cran, du plus léger au plus lourd
  double held_frame_ms = 0.0;    // coût d'un dessin tenu (SPAN et TemporalFix repris)
  double held_share = 0.0;       // part récente des dessins tenus, de 0 à 1
  double frame_budget_ms = 0.0;  // période de la source
};

// Le coût moyen d'une image source à ce cran, dessins tenus compris.
double sustained_ms(const ReserveCosts& costs, int cran);

// Le temps (en secondes de vidéo) que la réserve tient à ce cran avant son minimum ; infini si le cran tient
// en direct.
double drain_time_s(const ReserveState& state, const ReserveCosts& costs, int cran,
                    const ReservePolicy& policy);

// Le cran de l'image suivante. ceiling : le cran choisi dans les réglages, que la politique ne dépasse
// jamais.
int next_cran(const ReserveState& state, const ReserveCosts& costs, int current, int ceiling,
              const ReservePolicy& policy = {});

}  // namespace kirari::app::play
