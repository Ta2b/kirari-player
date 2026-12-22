// The engine preselection (engines.h): Vulkan everywhere, CUDA as well on an RTX card under Linux and
// Windows.
#include "core/engines.h"

namespace kirari::core {

std::vector<EngineOffer> recommend_engines(const SystemInfo& system) {
  const GpuInfo none;
  const GpuInfo& gpu = system.gpus.empty() ? none : system.gpus.front();
  const bool cuda = gpu.vendor == GpuVendor::Nvidia && gpu.tensor_cores && system.os != Os::MacOs;

  // Vulkan is always there and preselected; it is the recommended engine when CUDA does not suit this card.
  std::vector<EngineOffer> offers;
  offers.push_back(EngineOffer{.id = EngineId::Vulkan, .recommended = !cuda, .preselected = true});
  if (cuda) offers.push_back(EngineOffer{.id = EngineId::Cuda, .recommended = true, .preselected = true});
  return offers;
}

}  // namespace kirari::core
