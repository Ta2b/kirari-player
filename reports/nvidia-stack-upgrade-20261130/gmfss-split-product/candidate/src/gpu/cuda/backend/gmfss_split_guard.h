#pragma once

#include <expected>
#include <stop_token>

#include "core/types.h"

namespace kirari::gpu::cuda {
class GmfssFusedEngine;
bool gmfss_split_certificate_available() noexcept;

// Garde autonome au chargement, oracle complet CPU FP32 sur un dessin synthétique figé.
std::expected<void, Refusal> certify_gmfss_split115(GmfssFusedEngine& engine, const std::stop_token& stop);
}  // namespace kirari::gpu::cuda
