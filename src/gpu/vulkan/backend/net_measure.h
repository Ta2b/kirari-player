// Médiane commune au profil Vulkan, à l'autotuner et à la dérivation du SPAN FP8.
#pragma once

#include <span>

namespace kirari::gpu::vk::net {

// Médiane (moyenne des deux du milieu en nombre pair) ; 0 sans échantillon.
double median(std::span<const double> samples);

}  // namespace kirari::gpu::vk::net
