// Mode « Rapide » (Auto libre) : le temps de service mesuré par image, la contre-pression et le repli. Pur :
// le lecteur donne des instants (µs, horloge hôte) et des mesures, jamais d'horloge à lire ici.
//
// Aucun palier, aucun multiplicateur, aucune cadence visée : le producteur sort une image dès que le GPU
// peut la livrer à l'instant où elle sera vue (core/free_grid.h). Cette classe ne fixe que l'écart
// minimal entre deux images consécutives d'une paire, `step_us` : le temps de service mesuré d'une image
// × 1,10, élargi par la contre-pression quand des images sont perdues à l'écran.
//
// - Temps de service : la durée GPU propre à une image créée (jamais l'attente d'un slot du ring), moyenne
//   qui monte vite (une scène lourde : au plus ×2 par mesure, kRiseCap) et descend lentement (elle ne
//   s'emballe pas sur un coup de chance).
//   Une paire réduite à une image interpolée se mesure aussi ; une paire que l'écart a réduite à sa seule
//   source ne mesure rien et fait redescendre l'estimation (`starved`), sinon un à-coup du GPU la figerait
//   au-dessus de l'écart des sources et plus aucune paire ne la corrigerait (A12-12).
// - Contre-pression : une image sautée ou manquée à l'écran élargit l'écart tout de suite (× 1,12 par
//   image perdue, au plus × 2) ; elle ne se relâche qu'après 1 s sans perte, puis lentement (3 s).
// - Aucun repli : une paire que l'écart réduit à sa source laisse l'image d'origine à l'écran, et l'image
//   interpolée revient dès que le GPU suit. Couper RIFE qui ne suit plus du tout est l'affaire du lecteur
//   (app/play/live/motion_cut.h).
// - Mouvement fort anticipé : une paire en mouvement fort coûte bien plus par image (RIFE à chaque instant au
//   lieu du milieu et des poses). Son temps de service se mesure à part, et le lecteur, qui sait une paire à
//   l'avance qu'elle sera lourde, planifie son écart sur ce temps-là, avant que la chaîne ne décroche. Sans
//   mesure lourde encore, l'écart est celui d'une paire calme × kHeavyGuess.
// - Coût fixe et coût marginal (free_split.h) : mesurés à côté du temps moyen ; avec set_marginal, la grille
//   budgète chaque paire sur les deux au lieu du pas moyen (plan).
#pragma once

#include <array>
#include <cstdint>
#include <optional>

#include "core/free_split.h"

namespace kirari::core {

struct FreeInfo {
  double fps = 0.0;                   // images planifiées par seconde (fenêtre de 2 s)
  int load_pct = -1;                  // temps de service × cadence en % d'une seconde de GPU ; -1 : inconnu
  std::int64_t step_us = 0;           // l'écart de service planifié ; 0 : inconnu
  std::int64_t service_us = 0;        // le temps de service d'une image mesuré ; 0 : inconnu
  std::int64_t heavy_service_us = 0;  // le même, en mouvement fort ; 0 : pas encore mesuré
  double pressure = 1.0;              // contre-pression (1 : aucune)
  std::uint32_t lost = 0;             // images perdues depuis le début
  // Le coût fixe d'une paire et le coût d'une image, mesurés, quand la grille les suit (set_marginal) ; 0 :
  // inconnus ou budget au pas moyen.
  std::int64_t fixed_us = 0;
  std::int64_t marginal_us = 0;
};

// Ce que la grille reçoit pour la paire suivante, en µs de temps réel, marge et contre-pression comprises.
struct FreePlan {
  std::int64_t step_us = 0;  // le pas moyen (au moins l'écart minimal) ; avec fixed_us, le coût d'une image
  // Les deux coûts mesurés et suivis (set_marginal) : le coût fixe de la paire, et step_us est alors le coût
  // marginal, sans l'écart minimal (FreeInputs::fixed_us). Vide : le pas moyen.
  std::optional<std::int64_t> fixed_us;
};

class FreeRate {
 public:
  static constexpr double kMargin = 1.10;
  static constexpr double kPressureStep = 1.12;
  static constexpr double kPressureMax = 2.0;
  static constexpr std::int64_t kCalmUs = 1'000'000;     // sans perte avant que la pression se relâche
  static constexpr std::int64_t kReleaseUs = 3'000'000;  // constante de temps du relâchement
  // La cadence affichée (FreeInfo::fps) : les images des 2 dernières secondes, assez court pour suivre un
  // changement de plan, assez long pour ne pas sautiller.
  static constexpr std::int64_t kInfoWindowUs = 2'000'000;
  static constexpr std::int64_t kSettleUs = 1'200'000;  // après seek ou reprise : mesures ignorées
  // Le démarrage, après l'activation du mode (moteurs qui chauffent) : pertes et paires affamées ignorées ;
  // le temps de service y suit chaque mesure à moitié dans les deux sens (kStartFollow), une mesure bornée à
  // kStartCapUs par image. Ignorées comme après un seek, les mesures laisseraient 5 s à deux images par
  // paire : 48 i/s au plancher du VRR au lieu de 165, une dizaine d'images par seconde de moins sur une
  // minute.
  static constexpr std::int64_t kStartUs = 5'000'000;
  static constexpr double kStartFollow = FreeSplit::kStartFollow;
  // La moyenne du temps de service : vite quand une mesure monte (une scène lourde), lentement quand elle
  // descend (follow_cost, free_split.h).
  static constexpr double kRise = FreeSplit::kRise;
  static constexpr double kFall = FreeSplit::kFall;
  // Une mesure ne compte qu'à kRiseCap fois l'estimation au plus (hors démarrage). Journal d'une lecture
  // réelle (RTX 4070 Ti, CUDA, TFix + SPAN + RIFE 4.25, 165 Hz, rc.26) : après un plan presque fixe (SPAN
  // repris, médiane 0,4 ms, charge GPU 0 à 5 %), des passes de 23 à 66 ms ; l'écart planifié passait de 6,1 à
  // 24-50 ms et y restait 15 à 20 s, faute de paire mesurée pendant les dessins tenus : 5 à 33 i/s planifiées
  // au lieu de 165. Que ces passes viennent du GPU qui sort de ses fréquences de repos est déduit, pas
  // mesuré.
  static constexpr double kRiseCap = 2.0;
  // Une paire mesurée après kColdUs sans aucune paire (plan fixe, dessins tenus) ne fait pas monter
  // l'estimation : le GPU sort de ses fréquences de repos. Le même journal en rc.27, kRiseCap seul : ces
  // passes (24 à 44 ms) revenaient une à une entre les plans fixes et doublaient l'écart à chaque fois, 18 à
  // 35 ms pendant 45 s, 112 i/s en mouvement au lieu de 150. Une scène lourde, elle, enchaîne ses paires : la
  // deuxième la mesure. Les images que cette paire fait perdre ne poussent pas la contre-pression non plus
  // pendant kColdLossUs (le relevé des pertes passe toutes les 500 ms) : journal rc.27 suivant, pression
  // ×1,76 à ×2 à chaque sortie de plan fixe, sur un passage revu plusieurs fois.
  static constexpr std::int64_t kColdUs = 200'000;
  static constexpr std::int64_t kColdLossUs = 1'000'000;
  static constexpr std::int64_t kStartCapUs = 20'000;  // l'écart d'une demi-paire à 24 i/s, comme sans mesure
  static constexpr std::int64_t kMaxSampleUs = 300'000;
  static constexpr std::int64_t kBucketUs = 250'000;
  static constexpr double kHeavyGuess = 2.0;  // paire lourde jamais mesurée : coût d'une calme × 2

  // L'écart minimal entre deux images (période de l'écran ou du plafond), en µs de temps réel.
  void set_min_gap(std::int64_t us) { min_gap_us_ = us; }
  std::int64_t min_gap_us() const { return min_gap_us_; }

  // La part de l'estimation perdue par paire affamée : la pente d'une scène plus légère, vers zéro.
  static constexpr double kStarvedDecay = 0.12;

  // Une paire de `images` images calculées a occupé le GPU `busy_us`. Une image seule ne compte que si elle
  // est interpolée : une source seule (coupe, dessin tenu) ne dit rien du coût d'une image interpolée, à
  // l'appelant de ne pas la donner. `heavy` : une paire en mouvement fort, mesurée à part.
  void cost(int images, std::int64_t busy_us, std::int64_t now_us, bool heavy = false);
  // La même paire, image par image (free_split.h) : le coût fixe et le coût marginal, après cost() au même
  // instant (dont elle reprend le repos du GPU) ; une paire affamée, après starved(), y donne son coût fixe.
  // Mesurés toujours, ils ne planifient qu'avec set_marginal.
  void cost_split(const PairSplit& pair, std::int64_t now_us, bool heavy = false);
  // La grille budgète la paire sur le coût fixe et le coût marginal (plan) au lieu du pas moyen.
  void set_marginal(bool on) { marginal_ = on; }
  bool marginal() const { return marginal_; }
  // Une paire interpolée où l'écart n'a laissé que la source : rien n'est mesuré, donc rien ne confirme
  // l'estimation. Elle redescend de kStarvedDecay, jusqu'à ce qu'une paire porte de nouveau une image
  // interpolée et la mesure. `heavy` : la paire était planifiée sur le temps du mouvement fort.
  void starved(std::int64_t now_us, bool heavy = false);
  // `images` images planifiées par la paire qui vient d'être préparée.
  void produced(int images, std::int64_t now_us);
  // `lost` images sautées ou manquées à l'écran depuis le dernier appel ; celles qui suivent de près une
  // paire après un repos du GPU (kColdLossUs) sont comptées sans pousser la contre-pression.
  void missed(std::int64_t now_us, std::int64_t lost);
  // Seek, reprise, (re)chargement : les mesures du coût s'arrêtent kSettleUs.
  void settle(std::int64_t now_us);
  // Repart de zéro (le mode vient d'être activé).
  void reset(std::int64_t now_us);

  // Le temps de service d'une image, avec marge et pression, en µs de temps réel ; au moins l'écart
  // minimal. 0 tant qu'aucune mesure n'existe. `heavy` : pour une paire annoncée en mouvement fort.
  std::int64_t step_us(std::int64_t now_us, bool heavy = false) const;
  // Le pas de la paire suivante, et avec set_marginal les deux coûts dès qu'ils sont mesurés.
  FreePlan plan(std::int64_t now_us, bool heavy = false) const;
  double pressure(std::int64_t now_us) const;
  FreeInfo info(std::int64_t now_us) const;

 private:
  struct Bucket {
    std::int64_t index = -1;  // now_us / kBucketUs ; -1 : vide
    int produced = 0;
  };
  Bucket& bucket(std::int64_t now_us);
  int produced_in(std::int64_t now_us, std::int64_t span_us) const;  // les images des tranches de la durée

  std::int64_t min_gap_us_ = 0;
  bool marginal_ = false;
  FreeSplit split_;
  double service_us_ = 0.0;
  double heavy_us_ = 0.0;  // temps de service d'une image en mouvement fort ; 0 : jamais mesuré
  double pressure_ = 1.0;
  std::int64_t last_loss_us_ = 0;
  std::int64_t last_pair_us_ = 0;   // la dernière paire mesurée ou affamée
  std::int64_t cold_pair_us_ = -1;  // la dernière paire après un repos du GPU ; -1 : aucune
  std::int64_t settled_until_us_ = 0;
  std::int64_t started_until_us_ = 0;  // fin du démarrage (kStartUs après reset)
  std::uint32_t lost_total_ = 0;
  std::array<Bucket, 24> buckets_{};
};

}  // namespace kirari::core
