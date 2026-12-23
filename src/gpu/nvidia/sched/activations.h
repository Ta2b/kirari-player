// The activation area shared by the engines of a lane. Tested with a simulated pool (set_pool), without a
// card.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <utility>

#include "core/types.h"

namespace kirari::gpu::cuda {

// Activation memory shared by the engines of a backend lane (gpu/lanes.h): they run one after the other on
// its queue, so an area the size of the largest is enough. Without it, RIFE, SPAN and DistilDRBA each keep
// their own: several hundred MB more out of the 6 GB of a mobile RTX 4050. Three areas (CudaBackend::arena):
// upscaling; measurement and interpolation; GMFSS's pair. SPAN runs during RIFE or DistilDRBA without writing
// their memory.
class SharedActivations {
 public:
  SharedActivations() = default;
  SharedActivations(const SharedActivations&) = delete;
  SharedActivations& operator=(const SharedActivations&) = delete;
  SharedActivations(SharedActivations&&) = delete;
  SharedActivations& operator=(SharedActivations&&) = delete;
  ~SharedActivations();

  // At least bytes bytes; a larger area replaces the old one after the end of the work in progress on the
  // device (generation() changes). Refusal GpuMemoryExhausted: the area keeps at least its previous size
  // (remade at that size if the old one had to go for the attempt), for the engines already placed.
  std::expected<void, Refusal> reserve(std::int64_t bytes);
  void* data() const { return data_; }
  std::int64_t bytes() const { return bytes_; }
  std::uint64_t generation() const { return generation_; }
  // Allocation and release by the backend: in the pool, and the old area given back behind all lanes instead
  // of a cudaDeviceSynchronize, the last one too at destruction. Without them: cudaMalloc, and cudaFree after
  // synchronizing the device. The backend removes them before letting go of the area at its own destruction:
  // an area that outlived it is freed through cudaFree.
  void set_pool(std::function<void*(std::size_t)> alloc, std::function<void(void*)> release) {
    alloc_ = std::move(alloc);
    release_ = std::move(release);
  }

 private:
  void* allocate(std::size_t bytes);
  void release(void* memory);
  void* data_ = nullptr;
  std::function<void*(std::size_t)> alloc_;
  std::function<void(void*)> release_;
  std::int64_t bytes_ = 0;
  std::uint64_t generation_ = 0;
};

}  // namespace kirari::gpu::cuda
