#pragma once

#include <cstddef>
#include <span>

namespace kirari::tfix_research {

// Interpolation linéaire au rang (n−1)×0,99, indices de départ zéro. Entrée finie triée en ms.
// La décomposition du produit garde le calcul entier exact sans risque de débordement.
inline constexpr double sorted_window_p99_ms(std::span<const float> sorted_ms) {
  if (sorted_ms.empty()) return 0.0;
  const std::size_t last = sorted_ms.size() - 1;
  const std::size_t tail = (last % 100) * 99;
  const std::size_t lo = (last / 100) * 99 + tail / 100;
  const std::size_t hi = lo == last ? lo : lo + 1;
  return static_cast<double>(sorted_ms[lo]) +
         (static_cast<double>(sorted_ms[hi]) - sorted_ms[lo]) * static_cast<double>(tail % 100) / 100.0;
}

}  // namespace kirari::tfix_research
