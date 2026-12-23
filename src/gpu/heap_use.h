// How much of the card's memory is taken, from what the driver says (VK_EXT_memory_budget): the Vulkan
// backend reads it for the statistics, the player's screen once a chain is torn down.
#pragma once

#include <algorithm>
#include <cstdint>
#include <optional>

#include <vulkan/vulkan_core.h>

namespace kirari::gpu {

struct HeapUse {
  std::uint64_t used = 0;
  std::uint64_t total = 0;
};

// The largest DEVICE_LOCAL heap: its size, and how much of it is taken, all programs together (the size minus
// what the driver says is still available to the process). Nothing without such a heap. Pure.
inline std::optional<HeapUse> heap_use(const VkPhysicalDeviceMemoryProperties& memory,
                                       const VkPhysicalDeviceMemoryBudgetPropertiesEXT& budget) {
  std::optional<HeapUse> use;
  for (std::uint32_t i = 0; i < memory.memoryHeapCount; ++i) {
    const VkMemoryHeap& heap = memory.memoryHeaps[i];
    if ((heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0 || (use && heap.size <= use->total)) continue;
    const VkDeviceSize left =
        budget.heapBudget[i] > budget.heapUsage[i] ? budget.heapBudget[i] - budget.heapUsage[i] : 0;
    use = HeapUse{.used = heap.size - std::min(heap.size, left), .total = heap.size};
  }
  return use;
}

}  // namespace kirari::gpu
