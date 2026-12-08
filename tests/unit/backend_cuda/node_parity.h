// Parité par nœud, sur le modèle de test-backend-ops de llama.cpp : chaque noyau natif (SPAN, RIFE, warp,
// TemporalFix, GMFSS) est comparé à sa référence (CPU en double) par la même mesure, l'erreur
// quadratique normalisée NMSE = Σ (got − want)² / Σ want², sous un seuil propre au nœud. Les cas portent le
// tag [parite] : `kirari_backend_cuda_tests "[parite]"` les lance tous sur un poste CUDA, et le test
// CTest « parite: noeuds natifs » en fait autant. Chaque mesure s'écrit aussi dans le journal du test (INFO)
// et dans le rapport KIRARI_PARITE_REPORT, une ligne TSV par nœud, pour suivre les marges d'une version à
// l'autre.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

namespace kirari::test {

struct NodeParity {
  double nmse = 0.0;
  double worst = 0.0;  // plus grand écart absolu
  // La NMSE du pire morceau de kLocalSpan valeurs contiguës, rapportée à l'énergie moyenne du tenseur (un
  // morceau sombre ne divise pas par presque rien). Une tuile, un bord ou une bande faux se diluent dans la
  // NMSE globale (un bloc 8 × 8 faux de 0,44 passe le seuil 1e-2 du warp) : celle-ci les voit.
  double local_nmse = 0.0;
  std::size_t count = 0;
};

inline constexpr std::size_t kLocalSpan = 4096;

// Le plafond de la NMSE locale, en multiple du seuil global du nœud. Mesuré sur RTX 4070 Ti (pilote 620.85,
// ctest -L parite) : la plus haute NMSE locale vaut 0,29 du seuil global (warp.poses.flot), 0,21 pour la
// colle X2 de RIFE ; 4 garde plus de dix fois de marge et refuse une tuile fausse que la moyenne du tenseur
// diluait sous le seuil global.
inline constexpr double kLocalFactor = 4.0;

template <typename A, typename B>
NodeParity node_parity(std::span<const A> got, std::span<const B> want) {
  REQUIRE(got.size() == want.size());
  NodeParity p{.count = got.size()};
  double error = 0.0;
  double energy = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double w = static_cast<double>(want[i]);
    const double d = static_cast<double>(got[i]) - w;
    error += d * d;
    energy += w * w;
    p.worst = std::max(p.worst, std::abs(d));
  }
  p.nmse = energy > 0.0 ? error / energy : error;
  const double mean_energy = got.empty() ? 0.0 : energy / static_cast<double>(got.size());
  for (std::size_t from = 0; from < got.size(); from += kLocalSpan) {
    const std::size_t to = std::min(got.size(), from + kLocalSpan);
    double local_error = 0.0;
    double local_energy = 0.0;
    for (std::size_t i = from; i < to; ++i) {
      const double w = static_cast<double>(want[i]);
      const double d = static_cast<double>(got[i]) - w;
      local_error += d * d;
      local_energy += std::max(w * w, mean_energy);
    }
    if (local_energy > 0.0) p.local_nmse = std::max(p.local_nmse, local_error / local_energy);
  }
  return p;
}

// Le nœud passe si sa NMSE reste sous max_nmse et sa NMSE locale sous kLocalFactor · max_nmse ; la ligne du
// rapport s'écrit dans tous les cas.
template <typename A, typename B>
void check_node(const std::string& node, const std::vector<A>& got, const std::vector<B>& want,
                double max_nmse) {
  const NodeParity p = node_parity(std::span<const A>(got), std::span<const B>(want));
  INFO("parité " << node << " : NMSE " << p.nmse << " (seuil " << max_nmse << "), écart maximal " << p.worst
                 << ", NMSE locale " << p.local_nmse);
#ifdef KIRARI_PARITE_REPORT
  std::ofstream(KIRARI_PARITE_REPORT, std::ios::app)
      << node << '\t' << p.nmse << '\t' << max_nmse << '\t' << p.worst << '\t' << p.count << '\t'
      << p.local_nmse << '\n';
#endif
  CHECK(p.nmse <= max_nmse);
  CHECK(p.local_nmse <= kLocalFactor * max_nmse);
}

}  // namespace kirari::test
