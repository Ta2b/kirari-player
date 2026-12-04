// Médiane commune au profil Vulkan et à l'autotuner.
#pragma once

#include <span>

namespace kirari::gpu::vk::net {

// Médiane (moyenne des deux du milieu en nombre pair) ; 0 sans échantillon.
double median(std::span<const double> samples);

}  // namespace kirari::gpu::vk::net
