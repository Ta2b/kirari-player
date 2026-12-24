// Memory taken on a queue, from the device's current pool, which keeps the peak of playback
// (CudaBackend::tune_pool).
#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>
#include <expected>

#include "core/types.h"
#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/device_buffer.h"

namespace kirari::gpu::cuda {

// bytes at memory, in the order of stream; nullptr when refused.
template <typename T>
std::expected<void, Refusal> pool_malloc(T*& memory, std::size_t bytes, cudaStream_t stream) {
  void* taken = nullptr;
  const cudaError_t error = take_memory([&] { return cudaMallocAsync(&taken, bytes, stream); });
  memory = error == cudaSuccess ? static_cast<T*>(taken) : nullptr;
  return cuda_check(error, "cudaMallocAsync");
}

}  // namespace kirari::gpu::cuda
