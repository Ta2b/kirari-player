// What cuts a launch of the kernels that put one block per SM: how many there are, the shared memory a block
// can have, and the memory that the SMs share. C++20: read by nvcc too.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace kirari::gpu::cuda {

struct Card {
  int sms = 1;
  int major = 8;        // of the compute capability: 7 for an RTX 20, 8 for an RTX 30 or 40, 12 for an RTX 50
  bool turing = false;  // an RTX 20 (resident::kTuring)
  std::int64_t cache = 0;  // L2, bytes
};

// Of the current device.
inline cudaError_t read_card(Card& card) {
  int device = 0, cache = 0;
  cudaError_t error = cudaGetDevice(&device);
  if (error == cudaSuccess) error = cudaDeviceGetAttribute(&card.sms, cudaDevAttrMultiProcessorCount, device);
  if (error == cudaSuccess)
    error = cudaDeviceGetAttribute(&card.major, cudaDevAttrComputeCapabilityMajor, device);
  if (error == cudaSuccess) error = cudaDeviceGetAttribute(&cache, cudaDevAttrL2CacheSize, device);
  card.sms = std::max(card.sms, 1);
  card.turing = card.major < 8;
  card.cache = cache;
  return error;
}

// A kernel takes more than 48 KB of shared memory only once this was asked for it.
template <class Kernel>
cudaError_t allow_shared(Kernel* kernel, int bytes) {
  return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
}

}  // namespace kirari::gpu::cuda
