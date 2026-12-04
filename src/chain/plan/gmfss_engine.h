// Le moteur de calcul de GMFSS Fortuna Union (docs/interpolation.md) : TensorRT sur une NVIDIA où son module
// est installé et choisi (noyaux natifs ou graphes entiers), Vulkan partout ailleurs, ses deux graphes ONNX
// par le chemin commun des réseaux et les splats par nos noyaux. Le menu le propose dès que ses graphes sont
// là ; le moteur ouvert le confirme (BackendCaps::gmfss).
#pragma once

#include "core/engines.h"
#include "core/gpu_device.h"

namespace kirari::app::play {

struct GmfssTarget {
  GpuVendor vendor = GpuVendor::Other;
  bool tensorrt_present = false;  // le module TensorRT installé
  bool tensorrt_chosen = false;   // et choisi pour la lecture
};

constexpr core::EngineId gmfss_engine(const GmfssTarget& target) {
  const bool tensorrt =
      target.vendor == GpuVendor::Nvidia && target.tensorrt_present && target.tensorrt_chosen;
  return tensorrt ? core::EngineId::TensorRt : core::EngineId::Vulkan;
}

// Les moteurs qui font tourner GMFSS : tous ceux du lecteur.
constexpr bool gmfss_runs_on(core::EngineId engine) {
  switch (engine) {
    case core::EngineId::Vulkan:
    case core::EngineId::TensorRt:
      return true;
  }
  return false;
}

}  // namespace kirari::app::play
