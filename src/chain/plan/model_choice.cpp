// Le choix des modèles SPAN et RIFE d'une lecture ; le contrat est dans model_choice.h.
#include "chain/plan/model_choice.h"

#include <string_view>

namespace kirari::app::play {

std::span<const std::string_view> rife_preference(const GpuFacts& gpu) {
  if ((gpu.vendor == GpuVendor::Nvidia && gpu.tensor_cores) || (gpu.vendor == GpuVendor::Amd && gpu.wmma))
    return kRifeForRtx;
  return kRifeForOthers;
}

}  // namespace kirari::app::play
