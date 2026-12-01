// Parité par nœud, sur le modèle de test-backend-ops de llama.cpp : chaque noyau natif (SPAN, RIFE, warp,
// TemporalFix, GMFSS) est comparé à sa référence (CPU en double ou TensorRT) par la même mesure, l'erreur
// quadratique normalisée NMSE = Σ (got − want)² / Σ want², sous un seuil propre au nœud. Les cas portent le
// tag [parite] : `kirari_backend_tensorrt_tests "[parite]"` les lance tous sur un poste CUDA, et le test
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
  std::size_t count = 0;
};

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
  return p;
}

// Le nœud passe si sa NMSE reste sous max_nmse ; la ligne du rapport s'écrit dans tous les cas.
template <typename A, typename B>
void check_node(const std::string& node, const std::vector<A>& got, const std::vector<B>& want,
                double max_nmse) {
  const NodeParity p = node_parity(std::span<const A>(got), std::span<const B>(want));
  INFO("parité " << node << " : NMSE " << p.nmse << " (seuil " << max_nmse << "), écart maximal " << p.worst);
#ifdef KIRARI_PARITE_REPORT
  std::ofstream(KIRARI_PARITE_REPORT, std::ios::app)
      << node << '\t' << p.nmse << '\t' << max_nmse << '\t' << p.worst << '\t' << p.count << '\n';
#endif
  CHECK(p.nmse <= max_nmse);
}

}  // namespace kirari::test
