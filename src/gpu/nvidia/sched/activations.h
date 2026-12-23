// The activation area shared by the engines of a lane. Tested with a simulated pool (set_pool), without a
// card.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <functional>
#include <utility>
#include <vector>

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
  // The bytes an engine works in from the start of the area, declared at its load and at its calls.
  void used(std::int64_t end) { activation_peak_ = std::max(activation_peak_, end); }
  // The most that was declared.
  std::int64_t activation_peak() const { return activation_peak_; }
  // The region of an engine whose buffers lie above the activations (TemporalFix): those of all the engines
  // (activation_peak), its own (floor), and the regions placed before it, aligned on 256 bytes. The region is
  // recorded (or updated) at the call; an earlier region that changes size moves the later ones, which see it
  // at their next call (their offset changes). drop_region when the engine leaves.
  std::int64_t region_offset(const void* user, std::int64_t floor, std::int64_t bytes) {
    const auto found = std::ranges::find(regions_, user, &Region::user);
    if (found == regions_.end()) {
      regions_.push_back(Region{.user = user, .floor = floor, .bytes = bytes});
    } else {
      found->floor = floor;
      found->bytes = bytes;
    }
    std::int64_t base = activation_peak_;
    for (const Region& r : regions_) base = std::max(base, r.floor);
    std::int64_t offset = align(base);
    for (const Region& r : regions_) {
      if (r.user == user) break;
      offset = align(offset + r.bytes);
    }
    return offset;
  }
  // reserve for the engine user, whose region (region_offset) ends at bytes; joined: user already holds
  // this area. A refusal on an area user has not joined (a load, a move to another lane) also takes its
  // region back out: a failed engine would otherwise push the regions of the others up for the rest of the
  // session.
  std::expected<void, Refusal> reserve_region(const void* user, bool joined, std::int64_t bytes) {
    auto reserved = reserve(bytes);
    if (!reserved && !joined) drop_region(user);
    return reserved;
  }
  void drop_region(const void* user) {
    std::erase_if(regions_, [user](const Region& r) { return r.user == user; });
  }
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
  std::int64_t activation_peak_ = 0;
  static constexpr std::int64_t align(std::int64_t bytes) { return (bytes + 255) / 256 * 256; }
  struct Region {
    const void* user = nullptr;
    std::int64_t floor = 0;
    std::int64_t bytes = 0;
  };
  std::vector<Region> regions_;
};

}  // namespace kirari::gpu::cuda
