// What cuts a launch of the kernels that put one block per SM: how many there are, and the shared memory a
// block can have. C++20: read by nvcc too.
#pragma once

#include <algorithm>
#include <cuda_runtime_api.h>

namespace kirari::gpu::cuda {

struct Card {
  int sms = 1;
  bool turing = false;  // an RTX 20 (resident::kTuring)
};

// Of the current device.
inline cudaError_t read_card(Card& card) {
  int device = 0, major = 0;
  cudaError_t error = cudaGetDevice(&device);
  if (error == cudaSuccess) error = cudaDeviceGetAttribute(&card.sms, cudaDevAttrMultiProcessorCount, device);
  if (error == cudaSuccess) error = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
  card.sms = std::max(card.sms, 1);
  card.turing = major < 8;
  return error;
}

// A kernel takes more than 48 KB of shared memory only once this was asked for it.
template <class Kernel>
cudaError_t allow_shared(Kernel* kernel, int bytes) {
  return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
}

}  // namespace kirari::gpu::cuda
