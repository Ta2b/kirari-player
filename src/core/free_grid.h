// Grille « libre » des instants de sortie d'une paire de sources (mode Rapide, docs/interpolation.md).
//
// Pas de facteur, pas de grille uniforme : pour chaque paire (g, d), les instants t_k de (g.pts, d.pts] sont
// choisis à partir de l'horloge prédite et du temps de service mesuré :
//   t_0 = max(échéance suivante, dernier instant émis + écart minimal, horloge prédite à la fin du calcul)
//   t_{k+1} = t_k + max(écart minimal, temps de service × marge)         tant que t < d.pts.
// Un instant n'est jamais avant l'horloge prédite (il serait déjà passé quand l'image paraît) ; la dernière
// image de la paire est la source droite elle-même, qui remplace l'instant trop proche d'elle. Tout est en
// µs de temps de contenu (pts) : la phase se reporte d'une paire à l'autre (échéance suivante), sans dérive
// puisque chaque instant est un pts exact et non un compte d'images.
//
// Les instants sortent sous la forme de CadenceStep (t = (t_k − g)/(d − g) exact en µs), comme
// CadenceAccumulator : l'étage gpu n'a qu'une grille à lire.
#pragma once

#include <cstdint>
#include <expected>
#include <optional>

#include "core/cadence.h"

namespace kirari::core {

// Ce que le lecteur sait au moment de préparer une paire, en µs de temps de contenu.
struct FreeInputs {
  // Le pts qu'aura l'image qui serait soumise maintenant quand elle paraîtra à l'écran (horloge maître
  // prédite à l'instant de fin de calcul + retard vidéo mesuré). INT64_MIN : horloge inconnue, rien ne borne.
  std::int64_t ready_us = INT64_MIN;
  std::int64_t min_gap_us = 1;  // écart minimal entre deux images (période de l'écran ou du plafond)
  std::int64_t step_us = 0;     // temps de service × marge ; 0 : inconnu (deux images par paire)
  // Essai --marginal-service (core/free_split.h) : le coût fixe de la paire, source comprise, × marge ×
  // pression, et step_us est alors le coût d'une image interpolée. La paire tient autant d'images que le GPU
  // en fait après le coût fixe dans l'écart des sources, réparties à pas égal ; sa première ne tombe pas
  // avant que le coût fixe soit passé (ready_us + fixed_us). Vide : step_us est le pas moyen, comme avant
  // l'essai.
  std::optional<std::int64_t> fixed_us;
  // Le nombre maximal d'instants de la paire que le moteur accepte (1 à kMaxInstantsPerPair).
  std::size_t max_instants = kMaxInstantsPerPair;
  // Écran à fréquence fixe (sans VRR) : les instants tombent sur la grille des vsyncs, vsync_origin_us + k ×
  // vsync_period_us (temps de contenu, le pts où une image doit être pour paraître à un vsync). Une image ne
  // paraît ainsi jamais entre deux vsyncs : l'écart minimal devient la période, et un GPU trop lent laisse
  // l'image tenue un vsync de plus. 0 : VRR, aucune grille. L'origine suit la règle de choix de la session :
  // avec la grille des vblanks mesurée, le pts d'un instant tombe sur la date d'un vblank (VsyncPicker
  // arrondit au plus proche) ; sans elle, une demi-période après (choix par seuil de pts).
  std::int64_t vsync_period_us = 0;
  std::int64_t vsync_origin_us = 0;
  // Cadence « Stable » (play.toml interpolation.steady_pacing) : sur écran à fréquence fixe, le pas est
  // arrondi à un nombre entier de périodes, avec une hystérésis (FreeGrid::kSteadyDown) ; un pas de 6,4 ms à
  // 165 Hz devient 12,1 ms à chaque image au lieu d'une suite irrégulière de 6 et de 12 ms. Sans effet tant
  // que le pas tient dans une période, ni en VRR. Faux : « Maximale », le pas moyen du GPU, calé vsync par
  // vsync.
  bool steady = false;
};

class FreeGrid {
 public:
  // La source suivante, dans l'ordre de présentation.
  CadenceStep push(const SourceStamp& source, const FreeInputs& inputs);

  // La paire n'a pas été interpolée (coupe, dessin tenu, moteur absent) : la grille repart de la source
  // droite.
  void resync();

  // Une source sautée avant calcul, seek ou changement de plan : la prochaine source redevient l'origine.
  void reset();
  std::expected<void, Refusal> flush(std::uint32_t epoch);

  std::optional<std::int64_t> next_due_us() const { return next_due_; }

  // La dernière paire poussée n'a que sa source parce que le pas l'a voulu : ni l'horloge prédite ni
  // l'écart minimal n'empêchaient une image interpolée. Rien ne mesure alors le temps de service dont le
  // pas est tiré (FreeRate::starved, A12-12).
  bool starved() const { return starved_; }

  // Cadence Stable : le nombre de périodes ne redescend que si le pas tient dans une période de moins avec
  // cette marge (le pas mesuré oscille de quelques pour cent d'une paire à l'autre).
  static constexpr double kSteadyDown = 0.92;
  // Le nombre de périodes d'écran entre deux images en cadence Stable (1 hors du mode ou sans grille).
  int steady_periods() const { return periods_; }

 private:
  // Le pas d'une paire : le temps de service, la limite d'instants et l'écart minimal ; arrondi en cadence
  // Stable.
  std::int64_t pair_step(std::int64_t gap, const FreeInputs& inputs, std::int64_t vsync,
                         std::int64_t min_gap);
  // Essai --marginal-service : le pas égal qui loge dans la paire les images interpolées que le GPU fait
  // après son coût fixe (la source comprise) ; l'écart des sources (une image) quand le coût fixe n'en laisse
  // pas la place.
  static std::int64_t budget_step(std::int64_t gap, std::int64_t fixed_us, std::int64_t marginal_us);
  // Le pas arrondi à un nombre entier de périodes, avec l'hystérésis ; met periods_ à jour.
  std::int64_t steady_step(std::int64_t step, std::int64_t vsync);
  CadenceStep origin(const SourceStamp& source, GridEvent event);
  // La paire (left_, source) ; sans paire (époque périmée ou neuve, pts absent ou qui recule), l'étape à
  // rendre.
  struct Pair {
    SourceId left;
    std::int64_t g = 0;  // pts de la source gauche
    std::int64_t d = 0;  // pts de la source droite
  };
  std::expected<Pair, CadenceStep> pair_with(const SourceStamp& source);

  std::optional<SourceStamp> left_;
  std::optional<std::int64_t> next_due_;      // où l'instant suivant tomberait, au pas courant
  std::optional<std::int64_t> last_emitted_;  // dernier pts émis
  std::uint32_t epoch_ = 0;
  bool started_ = false;
  bool starved_ = false;
  int periods_ = 1;
};

}  // namespace kirari::core
