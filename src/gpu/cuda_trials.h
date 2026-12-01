// Capacités optionnelles annoncées par le module NVIDIA. La disposition de BackendInit ne change pas ;
// ce contrat de bits n'entre pas dans l'empreinte de disposition, afin qu'un ancien module ouvre encore
// les recettes qui ne demandent pas cette capacité.
#pragma once

#include <cstdint>

#include "gpu/backend.h"
#include "gpu/cuda_mode.h"

namespace kirari::gpu {

// --no-fused-graphs : exécution directe après qualification des graphes persistants de RIFE, TemporalFix
// et DistilDRBA, sans changer le choix des moteurs. Bit 17 libre dans BackendInit::trials.
inline constexpr std::uint32_t kTrialNoFusedGraphs = 1U << 17U;
// --rife-partitioned-graphs : encodeur ordinaire et blocs composés distincts, fin directe (TRT seul).
inline constexpr std::uint32_t kTrialRifePartitionedGraphs = 1U << 18U;
inline constexpr std::uint32_t kCudaBackendCapabilities =
    kCudaInferenceModes | kTrialTrtCacheOnly | kTrialNoFusedGraphs | kTrialRifePartitionedGraphs;

constexpr bool cuda_backend_supports_trials(std::uint32_t requested, std::uint32_t supported) {
  const std::uint32_t required = requested & kCudaBackendCapabilities;
  return (supported & required) == required;
}

}  // namespace kirari::gpu
