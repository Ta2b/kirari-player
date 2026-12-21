// The queue of the adopted Vulkan backend's engines, and what libplacebo must share its images with: pure,
// for placebo_open.cpp. Reference: libplacebo src/vulkan/context.c (find_qf, the command pools) and
// gpu_tex.c (an image is shared between the families of its pools only).
#pragma once

#include <cstdint>
#include <span>

#include <vulkan/vulkan_core.h>

namespace kirari::app::play {

inline constexpr std::uint32_t kPlaceboQueues = 1;  // pl_vulkan_params.queue_count

struct EngineQueueChoice {
  std::uint32_t family = 0;
  std::uint32_t index = 0;
  bool shared = true;               // queue 0 of its family, under libplacebo's lock
  std::uint32_t family_queues = 0;  // queues of its family, all created by libplacebo; 0: no lane
};

// The most specialized compute family, the one libplacebo takes for its async compute (find_qf): on a tie,
// the one with the most queues.
constexpr std::uint32_t compute_family(std::span<const VkQueueFamilyProperties> families,
                                       std::uint32_t graphics) {
  constexpr VkQueueFlags kMask = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_TRANSFER_BIT | VK_QUEUE_COMPUTE_BIT;
  if (graphics >= families.size()) return graphics;
  std::uint32_t best = graphics;
  for (std::uint32_t family = 0; family < families.size(); ++family) {
    const VkQueueFamilyProperties& f = families[family];
    if ((f.queueFlags & VK_QUEUE_COMPUTE_BIT) == 0) continue;
    const VkQueueFamilyProperties& b = families[best];
    if ((f.queueFlags & kMask) < (b.queueFlags & kMask) ||
        (f.queueFlags == b.queueFlags && f.queueCount > b.queueCount))
      best = family;
  }
  return best;
}

// The second queue of the graphics family, otherwise of the compute family; otherwise queue 0 of the compute
// family, shared under libplacebo's lock. extra_flags (MoltenVK only): a family outside libplacebo's that
// has them, before the shared queue.
constexpr EngineQueueChoice choose_engine_queue(std::span<const VkQueueFamilyProperties> families,
                                                std::uint32_t graphics, std::uint32_t transfer,
                                                VkQueueFlags extra_flags = 0) {
  const auto count = static_cast<std::uint32_t>(families.size());
  const std::uint32_t compute = compute_family(families, graphics);
  const auto computes = [&](std::uint32_t family) {
    return family < count && (families[family].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
  };
  for (const std::uint32_t family : {graphics, compute}) {
    if (computes(family) && families[family].queueCount > kPlaceboQueues)
      return EngineQueueChoice{.family = family,
                               .index = kPlaceboQueues,
                               .shared = false,
                               .family_queues = families[family].queueCount};
  }
  if (extra_flags != 0) {
    for (std::uint32_t family = 0; family < count; ++family) {
      const bool placebo = family == graphics || family == compute || family == transfer;
      if (!placebo && families[family].queueCount > 0 &&
          (families[family].queueFlags & extra_flags) == extra_flags)
        return EngineQueueChoice{.family = family, .index = 0, .shared = false};
    }
  }
  return EngineQueueChoice{.family = compute, .index = 0};
}

// libplacebo creates its images (the ring, the grade before the warp) shared between the families of its
// command pools only: graphics and transfer without async compute. Engines that write them from the compute
// family need that family among the pools, otherwise the image is read on another family without an
// ownership transfer (EXCLUSIVE: undefined contents; CONCURRENT: a family outside the list,
// VUID-vkQueueSubmit-pSubmits-04626). With async compute, libplacebo makes the compute family a pool.
constexpr bool needs_compute_pool(const EngineQueueChoice& engines,
                                  std::span<const VkQueueFamilyProperties> families, std::uint32_t graphics) {
  return engines.family != graphics && engines.family == compute_family(families, graphics);
}

}  // namespace kirari::app::play
