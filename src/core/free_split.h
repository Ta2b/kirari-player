// Mode Rapide, coût fixe et coût marginal (docs/interpolation.md) : le temps de service d'une paire séparé en
// un coût fixe et un coût marginal par image. Pur, comme free_rate.h.
//
// Le coût fixe d'une paire (mesures, TemporalFix, SPAN de b, grade avant le warp : environ 19 ms sur une
// RTX 4070 Ti avec TemporalFix) précède sa première image ; chaque image suivante ne coûte que sa passe RIFE
// et son warp (environ 4 ms). Le temps de service moyen (FreeRate) les mêle : F/n + c dépend du nombre
// d'images n que l'écart a lui-même choisi. Une paire réduite par la contre-pression mesure alors un coût
// moyen plus haut, qui réduit la suivante, et la remontée suit la descente lente de l'estimation (0,12 par
// paire) : relevé m4, 34 i/s planifiées pendant 4 s après cinq pertes (rapport d'enquête, § 2.3 et 4.2).
// Séparés, F et c ne dépendent plus de n : la grille en tire directement le nombre d'images que le GPU tient
// dans la paire (FreeGrid, FreeInputs::fixed_us). Le coût fixe pèse d'autant plus qu'il est haut : sous
// Vulkan (TemporalFix 12 ms et SPAN 15 ms par paire, RIFE et warp 5,4 ms par image), la simulation de
// free_marginal_test.cpp passe de 1,2 à 1,9 image par paire en VRR (déduit, pas mesuré).
//
// Les deux se lisent sur ce que main voit déjà écrit, sans rien demander au backend : la première image
// calculée d'une paire porte F + c (de sa soumission à son écriture, l'attente des mesures comprise), chaque
// suivante c seul (de la fin de la précédente à la sienne, LiveSettings::auto_written).
#pragma once

#include <cstdint>

namespace kirari::core {

// Ce qu'une paire a coûté, image par image, vu de main.
struct PairSplit {
  std::int64_t head_us = 0;  // la première image calculée, attente des mesures de la paire comprise
  std::int64_t tail_us = 0;  // les suivantes, ensemble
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
  // Une paire affamée par l'écart : rien ne la mesure, les deux coûts redescendent de `decay` (A12-12).
  void starved(double decay, bool heavy);

  // Connu dès qu'une paire a donné les deux.
  bool known() const { return fixed_known_ && marginal_us_ > 0.0; }
  double fixed_us() const { return fixed_us_; }
  // Le coût d'une image en mouvement fort : le sien s'il est mesuré, jamais moins qu'une paire calme ; sinon
  // celui d'une paire calme × `heavy_guess`.
  double marginal_us(bool heavy, double heavy_guess) const;
  double heavy_marginal_us() const { return heavy_marginal_us_; }

 private:
  double fixed_us_ = 0.0;
  double marginal_us_ = 0.0;
  double heavy_marginal_us_ = 0.0;  // 0 : jamais mesuré
  bool fixed_known_ = false;        // un coût fixe nul est une mesure (chaîne sans SPAN ni TemporalFix)
};

}  // namespace kirari::core
