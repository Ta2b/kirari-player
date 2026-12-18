// The worst difference of a comparison: std::max(worst, NaN) returns the earlier worst, so that a NaN output
// would leave the test green. A NaN returns +inf, which the rest keeps.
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
