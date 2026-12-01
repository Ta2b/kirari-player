#pragma once

#include <cstddef>
#include <expected>
#include <span>
#include <vector>

#include "core/types.h"

namespace kirari::prepare {
// Conserve les tours de convolution FP16 ; promeut le flot, les coordonnées et le mélange en FP32.
// Seule la dérivation exacte d'IFNet 1080p t2 est acceptée.
std::expected<std::vector<std::byte>, Refusal> gmfss_flow_precision(std::span<const std::byte> source);
}  // namespace kirari::prepare
