// Bounded sub-allocator of device memory: blocks per memory type (and per layout, linear for buffers, optimal
// for images, which avoids the buffer-image granularity), cut at the first free slot and stitched back on
// release. A request that exceeds the budget, or that the device refuses, is refused by name
// (GpuMemoryExhausted), never reduced. Host-visible blocks stay mapped for their whole life. Like the
// context, the allocator belongs to the thread that uses it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <vector>

#include "core/types.h"
#include "gpu/heap_use.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/vulkan.h"

namespace kirari::gpu::vk {

enum class MemoryUse : std::uint8_t {
  Device,    // read and written by the GPU alone; DEVICE_LOCAL preferably
  Upload,    // written by the host, read by the GPU: HOST_VISIBLE and HOST_COHERENT, DEVICE_LOCAL preferably
  Readback,  // written by the GPU, read by the host: HOST_VISIBLE and HOST_COHERENT, HOST_CACHED preferably
};

enum class Tiling : std::uint8_t { Linear, Optimal };

struct MemoryLimits {
  // A larger request has its own block, at its exact size, and so have images. Where the driver refuses a
  // block (another program holds the card's memory), a small request takes a quarter of one, then only its
  // size.
  VkDeviceSize block_size = VkDeviceSize{64} << 20U;
  VkDeviceSize budget = VkDeviceSize{2} << 30U;  // total of the blocks reserved on the device
  // Bytes of own blocks (larger than a block) kept empty in reserve: the networks' tensors and the 4K outputs
  // come back to the same sizes at each chain change, and each vkAllocateMemory costs milliseconds. 0: given
  // back at once.
  VkDeviceSize large_spares = 0;
};

// Limits for the size of the device: a budget of three quarters of the largest DEVICE_LOCAL heap, minus 512
// MiB left to the display and the other programs, never below the 2 GiB default (16 GiB of an RX 9070 XT:
// 11.5 GiB; 6 GiB of a mobile RTX 4050: 4 GiB). With VK_EXT_memory_budget enabled on the device, the budget
// is what the driver says is available to the process on this heap at this moment (its budget minus its
// usage: the ring and the display are already in it), minus the same reserve, without exceeding the
// three-quarter rule or going below 1 GiB. The reserve of own blocks: an eighth of the budget, at most 1 GiB.
MemoryLimits device_limits(const VkContext& context);

// What heap_use says of the context's card at this moment (gpu/heap_use.h). Nothing without
// VK_EXT_memory_budget. Callable from any thread.
std::optional<HeapUse> device_heap_use(const VkContext& context);

// Memory types allowed for use, from the preferred to the last resort (at equal score, the driver's order):
// when vkAllocateMemory runs short on one (the 256 MiB BAR without ReBAR, on a mobile RTX 4050 or an old
// card), the allocator moves to the next, the host-visible system memory for an upload buffer. For the device
// only, only the DEVICE_LOCAL types when there are any: a tensor in system memory would make the network tens
// of times slower without saying so; the named refusal, which the chain knows how to work around, is better.
std::vector<std::uint32_t> memory_candidates(const VkPhysicalDeviceMemoryProperties& properties,
                                             std::uint32_t allowed, MemoryUse use);

class MemoryAllocator;

// A portion of a block, given back to the allocator at its destruction. The allocator must outlive it.
class Allocation {
 public:
  Allocation() = default;
  Allocation(Allocation&& other) noexcept;
  Allocation& operator=(Allocation&& other) noexcept;
  Allocation(const Allocation&) = delete;
  Allocation& operator=(const Allocation&) = delete;
  ~Allocation();

  VkDeviceMemory memory() const { return memory_; }
  VkDeviceSize offset() const { return offset_; }
  VkDeviceSize size() const { return size_; }
  // Start of the portion in the block's mapping; nullptr if the block is not visible.
  std::byte* mapped() const { return mapped_; }

 private:
  friend class MemoryAllocator;
  void release();

  MemoryAllocator* owner_ = nullptr;
  std::uint64_t block_ = 0;
  VkDeviceMemory memory_ = VK_NULL_HANDLE;
  VkDeviceSize offset_ = 0;
  VkDeviceSize size_ = 0;
  std::byte* mapped_ = nullptr;
};

class MemoryAllocator {
 public:
  // Refusal: FieldOutOfRange (zero block, budget smaller than a block).
  static std::expected<std::unique_ptr<MemoryAllocator>, Refusal> create(const VkContext& context,
                                                                         MemoryLimits limits = {});

  MemoryAllocator(const MemoryAllocator&) = delete;
  MemoryAllocator& operator=(const MemoryAllocator&) = delete;
  MemoryAllocator(MemoryAllocator&&) = delete;
  MemoryAllocator& operator=(MemoryAllocator&&) = delete;
  ~MemoryAllocator();

  // Refusal: FeatureUnavailable (no memory type fits), GpuMemoryExhausted (budget reached, or
  // vkAllocateMemory short on every candidate type), VulkanCallFailed.
  std::expected<Allocation, Refusal> allocate(const VkMemoryRequirements& requirements, MemoryUse use,
                                              Tiling tiling);

  const MemoryLimits& limits() const { return limits_; }
  VkDeviceSize reserved() const { return reserved_; }  // bytes of the blocks allocated on the device
  VkDeviceSize used() const { return used_; }          // bytes of the live portions
  std::size_t block_count() const { return blocks_.size(); }
  // Empty blocks kept in reserve (one per type and tiling, of a block's size; own blocks up to large_spares
  // bytes): the next request takes them back without vkAllocateMemory; the budget takes them back first when
  // it is short.
  std::size_t spare_count() const;

 private:
  struct Range {
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
  };
  struct Block {
    std::uint64_t id = 0;
    std::uint32_t type = 0;
    Tiling tiling = Tiling::Linear;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    std::byte* mapped = nullptr;
    std::vector<Range> free;  // sorted by offset, without two contiguous portions
    std::size_t live = 0;     // live portions
  };

  MemoryAllocator(const VkContext& context, MemoryLimits limits);
  // heap_full: vkAllocateMemory short on this type (not the budget, common to all types).
  std::expected<Block*, Refusal> new_block(std::uint32_t type, Tiling tiling, VkDeviceSize size,
                                           bool& heap_full);
  // Gives the block back to the device; returns the iterator of the next block.
  std::vector<std::unique_ptr<Block>>::iterator free_block(std::vector<std::unique_ptr<Block>>::iterator at);
  // Gives back the empty blocks in reserve until needed bytes fit in the budget (all of them for the largest
  // size).
  void evict_spares(VkDeviceSize needed);
  static bool carve(Block& block, VkDeviceSize size, VkDeviceSize alignment, VkDeviceSize& offset);
  void release(std::uint64_t block, VkDeviceSize offset, VkDeviceSize size);

  const VkContext& context_;
  MemoryLimits limits_;
  VkPhysicalDeviceMemoryProperties properties_{};
  std::vector<std::unique_ptr<Block>> blocks_;
  std::uint64_t next_id_ = 1;
  VkDeviceSize reserved_ = 0;
  VkDeviceSize used_ = 0;

  friend class Allocation;
};

}  // namespace kirari::gpu::vk
