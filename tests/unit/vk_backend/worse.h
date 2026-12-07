// Le pire écart d'une comparaison : std::max(pire, NaN) rend le pire d'avant, si bien qu'une sortie NaN
// laisserait le test vert (A07-S3 S3-01). Un NaN rend +inf, que la suite garde.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

namespace kirari::gpu::vk::test {

template <class T>
T worse(T worst, T d) {
  return std::isnan(d) ? std::numeric_limits<T>::infinity() : std::max(worst, d);
}

}  // namespace kirari::gpu::vk::test
