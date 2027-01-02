// The engine preselection (engines.h): Vulkan everywhere, CUDA as well on an RTX card under Linux and
// Windows.
#include "core/engines.h"

namespace kirari::core {

std::vector<EngineOffer> recommend_engines(const SystemInfo& system) {
  const GpuInfo none;
  const GpuInfo& gpu = system.gpus.empty() ? none : system.gpus.front();
  const bool cuda = gpu.vendor == GpuVendor::Nvidia && gpu.tensor_cores && system.os != Os::MacOs;
  const bool metal = system.os == Os::MacOs && gpu.vendor == GpuVendor::Apple;

  // Vulkan is always there and preselected; Metal is offered alongside Vulkan on Apple Silicon so users can
  // compare both backends directly, and CUDA is recommended on RTX cards under Linux and Windows.
  std::vector<EngineOffer> offers;
  offers.push_back(EngineOffer{.id = EngineId::Vulkan, .recommended = !cuda, .preselected = true});
  if (metal) offers.push_back(EngineOffer{.id = EngineId::Metal, .recommended = false, .preselected = true});
  if (cuda) offers.push_back(EngineOffer{.id = EngineId::Cuda, .recommended = true, .preselected = true});
  return offers;
}

}  // namespace kirari::core
