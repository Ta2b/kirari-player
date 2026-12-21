// The measurement card's traits (card_rules.h, tuned_card) read from the current device, for the kernels that
// choose their tuned path alone at creation, and from the backend's properties: one rule for both.
#pragma once

#include <cuda_runtime_api.h>

#include "gpu/nvidia/card_rules.h"

namespace kirari::gpu::cuda {

inline bool tuned_card(const cudaDeviceProp& properties) {
  return tuned_card(properties.major, properties.minor, properties.multiProcessorCount);
}

// False when the device cannot be read; the refused call's error is cleared, so that it does not fail the
// next launch.
inline bool tuned_device() {
  int device = 0, major = 0, minor = 0, multiprocessors = 0;
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
      cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
    static_cast<void>(cudaGetLastError());
    return false;
  }
  return tuned_card(major, minor, multiprocessors);
}

}  // namespace kirari::gpu::cuda
