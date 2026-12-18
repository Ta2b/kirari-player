// Median shared by the Vulkan profile and the autotuner.
#pragma once

#include <span>

namespace kirari::gpu::vk::net {

// Median (mean of the two middle values for an even count); 0 without a sample.
double median(std::span<const double> samples);

}  // namespace kirari::gpu::vk::net
