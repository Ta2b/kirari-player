// The engine preselection (engines.h): Vulkan everywhere, CUDA as well on an RTX card under Linux and
// Windows.
#include "core/engines.h"

namespace kirari::core {
namespace {

// A vendor-specific inference engine: badge, and the condition that makes it useful.
EngineOffer vendor_engine(EngineId id, Badge only, bool fits) {
  EngineOffer offer{.id = id,
                    .delivery = Delivery::Download,
                    .badges = {only},
                    .reason = fits ? Reason::FastestForThisGpu : Reason::NoMatchingGpu,
                    .relevant = fits,
                    .preselected = fits};
  if (fits) offer.badges.insert(offer.badges.begin(), Badge::Recommended);
  return offer;
}

}  // namespace

std::vector<EngineOffer> recommend_engines(const SystemInfo& system) {
  const GpuInfo none;
  const GpuInfo& gpu = system.gpus.empty() ? none : system.gpus.front();
  const bool rtx = gpu.vendor == GpuVendor::Nvidia && gpu.tensor_cores;

  std::vector<EngineOffer> offers;
  offers.push_back(EngineOffer{.id = EngineId::Vulkan,
                               .delivery = Delivery::Bundled,
                               .badges = {},
                               .reason = Reason::AlwaysIncluded,
                               .relevant = true,
                               .preselected = true});

  if (rtx && system.os != Os::MacOs) offers.push_back(vendor_engine(EngineId::Cuda, Badge::NvidiaOnly, rtx));

  // Vulkan is recommended when no faster engine suits this GPU.
  bool faster_engine = false;
  for (const EngineOffer& offer : offers) {
    faster_engine |= offer.id != EngineId::Vulkan && offer.reason == Reason::FastestForThisGpu;
  }
  offers.front().badges = {faster_engine ? Badge::Compatibility : Badge::Recommended};
  return offers;
}

}  // namespace kirari::core
