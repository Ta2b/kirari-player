#pragma once

#include <cstddef>
#include <expected>
#include <span>
#include <vector>

#include "core/types.h"

namespace kirari::prepare {
// Convolutions/poids FP16 d'origine, tout le reste du calcul FP32, I/O FP16.
// Seule la dérivation exacte d'IFNet 1080p t2 est acceptée.
std::expected<std::vector<std::byte>, Refusal> gmfss_nonconv_precision(std::span<const std::byte> source);
}  // namespace kirari::prepare
