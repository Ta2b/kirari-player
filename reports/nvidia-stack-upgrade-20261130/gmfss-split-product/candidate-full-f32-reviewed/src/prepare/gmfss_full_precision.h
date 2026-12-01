#pragma once

#include <cstddef>
#include <expected>
#include <span>
#include <vector>

#include "core/types.h"

namespace kirari::prepare {
// Poids d'origine promus exactement en FP32 ; calcul FP32, I/O FP16.
// Seule la dérivation exacte d'IFNet 1080p t2 est acceptée.
std::expected<std::vector<std::byte>, Refusal> gmfss_full_precision(std::span<const std::byte> source);
}  // namespace kirari::prepare
