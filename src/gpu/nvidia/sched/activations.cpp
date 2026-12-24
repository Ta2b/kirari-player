#include "gpu/nvidia/sched/activations.h"

#include <cuda_runtime_api.h>
#include <format>

#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/cuda_warn.h"
#include "gpu/nvidia/device_buffer.h"

namespace kirari::gpu::cuda {

SharedActivations::~SharedActivations() {
  if (data_ == nullptr) return;
  if (release_) {
    release_(data_);
  } else {
    cuda_warn(cudaFree(data_), "cudaFree");
  }
}

void* SharedActivations::allocate(std::size_t bytes) {
  if (alloc_) return alloc_(bytes);
  void* memory = nullptr;
  if (device_malloc(&memory, bytes) != cudaSuccess) {
    static_cast<void>(clear_error());
    return nullptr;
  }
  return memory;
}

void SharedActivations::release(void* memory) {
  // The engines already placed on the zone may still be working there: returned behind all lanes when the
  // backend takes care of it, otherwise after synchronizing the device.
  if (release_) {
    release_(memory);
    return;
  }
  cuda_warn(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  cuda_warn(cudaFree(memory), "cudaFree");
}

std::expected<void, Refusal> SharedActivations::reserve(std::int64_t bytes) {
  if (bytes <= bytes_) return {};
  const auto refused = [bytes] {
    return refuse(RefusalCode::GpuMemoryExhausted,
                  std::format("shared activations: {} MB refused by cudaMalloc", bytes >> 20));
  };
  // The new zone first, the old one intact: a refusal does not leave a freed pointer to the engines already
  // placed.
  void* fresh = allocate(static_cast<std::size_t>(bytes));
  if (fresh == nullptr) {
    if (data_ == nullptr) return refused();
    // No room for both zones at once: the old one goes before the new attempt (the backend's pool takes it
    // back in queue order, and purges itself before refusing).
    const std::int64_t kept = bytes_;
    release(data_);
    data_ = nullptr;
    bytes_ = 0;
    ++generation_;
    fresh = allocate(static_cast<std::size_t>(bytes));
    if (fresh == nullptr) {
      // Refusal for the engine that asked for more, and only it: the engines already placed get back a zone
      // of the old size (a new address, generation has changed). If even that is refused, each asks for it
      // again at its launch (its place in the zone) and only the one that does not get it fails.
      data_ = allocate(static_cast<std::size_t>(kept));
      if (data_ != nullptr) bytes_ = kept;
      return refused();
    }
  } else if (data_ != nullptr) {
    release(data_);
  }
  data_ = fresh;
  bytes_ = bytes;
  ++generation_;
  return {};
}

}  // namespace kirari::gpu::cuda
