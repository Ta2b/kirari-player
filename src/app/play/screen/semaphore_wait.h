// A host wait for a timeline semaphore that another API signals: CUDA, on the ring's slots (core/ring.h).
//
// Under Linux, NVIDIA's vkWaitSemaphores is not woken by such a signal: it looks at the semaphore every 10
// ms, counted from its own start, whatever its timeout. L4, driver 580.82.07: a signal after 3.5 ms seen
// at 10.1 ms, one after 22.2 ms at 30.3; those of the device's own queues are seen within 0.1 ms. The
// counter, read every 0.2 ms, gives it 0.14 ms late (median), for 3 % of a core while the wait lasts.
// (https://forums.developer.nvidia.com/t/289972: the same 10 ms, and not under Windows.)
#pragma once

#include <chrono>
#include <cstdint>
#include <thread>

#include <vulkan/vulkan_core.h>

namespace kirari::app::play {

// VK_SUCCESS once semaphore has reached value, VK_TIMEOUT after timeout_ns, or the error of the read.
inline VkResult wait_by_counter(PFN_vkGetSemaphoreCounterValue counter, VkDevice device,
                                VkSemaphore semaphore, std::uint64_t value, std::uint64_t timeout_ns) {
  constexpr std::chrono::microseconds kLook{200};
  const auto until = std::chrono::steady_clock::now() + std::chrono::nanoseconds(timeout_ns);
  while (true) {
    std::uint64_t reached = 0;
    if (const VkResult read = counter(device, semaphore, &reached); read != VK_SUCCESS) return read;
    if (reached >= value) return VK_SUCCESS;
    if (std::chrono::steady_clock::now() >= until) return VK_TIMEOUT;
    std::this_thread::sleep_for(kLook);
  }
}

}  // namespace kirari::app::play
