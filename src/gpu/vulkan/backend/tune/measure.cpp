// Median shared by the Vulkan profile and the autotuner; the contract is in measure.h.
#include "gpu/vulkan/backend/tune/measure.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace kirari::gpu::vk::net {

double median(std::span<const double> samples) {
  if (samples.empty()) return 0.0;
  std::vector<double> sorted(samples.begin(), samples.end());
  std::ranges::sort(sorted);
  const std::size_t n = sorted.size();
  return n % 2 == 1 ? sorted[n / 2] : 0.5 * (sorted[(n / 2) - 1] + sorted[n / 2]);
}

}  // namespace kirari::gpu::vk::net
