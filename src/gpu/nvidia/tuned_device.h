// The measurement card's rule (card_rules.h, tuned_card: name and traits) read from the current device, for
// the kernels that choose their tuned path alone at creation, and from the backend's properties: one rule for
// both.
#pragma once

#include <cuda_runtime_api.h>

#include "gpu/nvidia/card_rules.h"

namespace kirari::gpu::cuda {

inline bool tuned_card(const cudaDeviceProp& properties) {
  return tuned_card(properties.name, properties.major, properties.minor, properties.multiProcessorCount);
}

// False when the device cannot be read; the refused call's error is cleared, so that it does not fail the
// next launch. Called when an engine is created, never per frame.
inline bool tuned_device() {
  int device = 0;
  cudaDeviceProp properties{};
  if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&properties, device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  return tuned_card(properties);
}

}  // namespace kirari::gpu::cuda
