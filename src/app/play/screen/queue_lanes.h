// The extra compute lanes of the adopted Vulkan backend: pure, for placebo_open.cpp.
#pragma once

#include <algorithm>
#include <cstdint>

namespace kirari::app::play {

// libplacebo creates all the queues of each family it uses (VkDeviceQueueCreateInfo::queueCount = the
// family's), but pl_vulkan_queue::count only counts those of its pool (queue_count, 1 here). The lanes are
// therefore counted on the family: the queues following the backend's, at most two.
constexpr std::uint32_t backend_lanes(std::uint32_t family_queues, std::uint32_t backend_index) {
  return family_queues > backend_index + 1 ? std::min(family_queues - backend_index - 1, 2U) : 0;
}

}  // namespace kirari::app::play
