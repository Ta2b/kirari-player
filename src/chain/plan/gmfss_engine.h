// The compute engine of GMFSS Fortuna Union (docs/interpolation.md): CUDA (our native kernels) on an NVIDIA
// card where its module is present and chosen, Vulkan everywhere else, its two ONNX graphs through the shared
// network path and the splats through our kernels. The menu offers it as soon as its graphs are there; the
// open engine confirms it (BackendCaps::gmfss).
#pragma once

#include "core/engines.h"
#include "core/gpu_device.h"

namespace kirari::app::play {

struct GmfssTarget {
  GpuVendor vendor = GpuVendor::Other;
  bool cuda_present = false;  // the CUDA module present
  bool cuda_chosen = false;   // and chosen for playback
};

constexpr core::EngineId gmfss_engine(const GmfssTarget& target) {
  const bool on_cuda = target.vendor == GpuVendor::Nvidia && target.cuda_present && target.cuda_chosen;
  return on_cuda ? core::EngineId::Cuda : core::EngineId::Vulkan;
}

// The engines that run GMFSS: all of the player's.
constexpr bool gmfss_runs_on(core::EngineId engine) {
  switch (engine) {
    case core::EngineId::Vulkan:
    case core::EngineId::Cuda:
      return true;
  }
  return false;
}

}  // namespace kirari::app::play
