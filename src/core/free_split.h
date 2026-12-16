// Mode Rapide, coût fixe et coût marginal (docs/interpolation.md) : le temps de service d'une paire séparé en
// un coût fixe et un coût marginal par image. Pur, comme free_rate.h.
//
// Le coût fixe d'une paire (mesures, TemporalFix, SPAN de b, grade avant le warp : environ 19 ms sur une
// RTX 4070 Ti avec TemporalFix sous CUDA, 27 ms sous Vulkan) précède sa première image ; chaque image
// interpolée suivante ne coûte que sa passe RIFE et son warp (environ 4 ms, 5,4 sous Vulkan). Le temps de
// service moyen (FreeRate) les mêle : F/n + c dépend du nombre d'images n que l'écart a lui-même choisi. Une
// paire réduite par la contre-pression mesure alors un coût moyen plus haut, qui réduit la suivante, et la
// remontée suit la descente lente de l'estimation (0,12 par paire) : relevé m4, 34 i/s planifiées pendant 4 s
// après cinq pertes (rapport d'enquête, § 2.3 et 4.2). Séparés, F et c ne dépendent plus de n : la grille en
// tire directement le nombre d'images que le GPU tient dans la paire (FreeGrid, FreeInputs::fixed_us).
//
// Les deux se lisent sur ce que main voit déjà écrit, sans rien demander au backend : la première image
// calculée d'une paire porte F + c (de sa soumission à son écriture, l'attente des mesures comprise), chaque
// image interpolée suivante c seul (de la fin de la précédente à la sienne, LiveSettings::auto_written).
// - La source, déjà agrandie, ne coûte que son écriture (0,5 ms contre 5,4) et ne paraît que si un instant
//   tombe près d'elle : elle ne compte pas. Comptée comme une image, elle tirait c vers le bas, et la
//   simulation de la chaîne Vulkan à 165 Hz donnait 1,55 image par paire contre 2,00 au pas moyen.
// - Une paire que l'écart a réduite à sa source mesure F à elle seule (F + l'écriture de la source) : F ne
//   redescend pas à l'aveugle comme le temps moyen (FreeRate::starved). Saturée (38 ms fixes), la descente
//   rouvrait un instant que le GPU livrait en retard : 9 % des paires, 289 images perdues en 50 s.
// Simulation de free_marginal_test.cpp, chaîne Vulkan (27,4 ms fixes, 5,4 par image, déduit, pas mesuré) :
// 1,28 → 1,93 image par paire en VRR, neutre à 165 Hz sans VRR (2,00 → 1,94).
#pragma once

#include <cstdint>

namespace kirari::core {

// Ce qu'une paire a coûté, image par image, vu de main.
struct PairSplit {
  std::int64_t head_us = 0;  // la première image calculée, attente des mesures de la paire comprise
  bool head_source = false;  // cette première image est la source : aucune image interpolée calculée
  std::int64_t tail_us = 0;  // les images interpolées suivantes, ensemble, sans la source
  int tail_images = 0;
};

// Une estimation qui suit une nouvelle mesure : vite quand elle monte, lentement quand elle descend ; au
// démarrage, à moitié dans les deux sens. La première mesure, elle, la fixe : à l'appelant.
void follow_cost(double& estimate, double sample, bool starting);

class FreeSplit {
 public:
  static constexpr double kRise = 0.6;
  static constexpr double kFall = 0.12;
  static constexpr double kStartFollow = 0.5;

  // Une paire mesurée. `cap_us` borne la mesure d'une image (une passe qui chauffe), deux fois pour la
  // première, qui porte aussi le coût fixe. Hors démarrage, une mesure ne compte qu'à `rise` fois
  // l'estimation au plus (FreeRate::kRiseCap, 1 après un repos du GPU). `heavy` : mouvement fort, son coût
  // marginal se tient à part ; le coût fixe ne dépend pas du mouvement.
  void observe(const PairSplit& pair, bool starting, std::int64_t cap_us, double rise, bool heavy);

  // Connu dès qu'une paire a donné les deux.
  bool known() const { return fixed_known_ && marginal_us_ > 0.0; }
  // Le coût d'une paire réduite à sa source : ce qui précède la première image et la source elle-même.
  double fixed_us() const { return fixed_us_; }
  // Le coût d'une image en mouvement fort : le sien s'il est mesuré, jamais moins qu'une paire calme ; sinon
  // celui d'une paire calme × `heavy_guess`.
  double marginal_us(bool heavy, double heavy_guess) const;
  double heavy_marginal_us() const { return heavy_marginal_us_; }

 private:
  void observe_fixed(double fixed, bool starting, double rise);

  double fixed_us_ = 0.0;
  double marginal_us_ = 0.0;
  double heavy_marginal_us_ = 0.0;  // 0 : jamais mesuré
  bool fixed_known_ = false;        // un coût fixe nul est une mesure (chaîne sans SPAN ni TemporalFix)
};

}  // namespace kirari::core
