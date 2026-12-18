// Timeline semaphores: each submission waits for and signals values, on the GPU. The host only reads the
// current value to observe a state; it only waits in the tests and in host uploads or read-backs
// (VkContext::wait_on_host).
#pragma once

#include <cstdint>
#include <expected>

#include "core/types.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/functions.h"
#include "gpu/vulkan/compute/refuse.h"
#include "gpu/vulkan/compute/vulkan.h"

namespace kirari::gpu::vk {

// A timeline VkSemaphore, with initial value initial, exportable to these descriptor types (none by default).
// The owner destroys it.
std::expected<VkSemaphore, Refusal> create_timeline(const DeviceFunctions& fn, VkDevice device,
                                                    std::uint64_t initial,
                                                    VkExternalSemaphoreHandleTypeFlags exports = 0);

class TimelineSemaphore {
 public:
  static std::expected<TimelineSemaphore, Refusal> create(const VkContext& context, std::uint64_t initial = 0,
                                                          VkExternalSemaphoreHandleTypeFlags exports = 0);

  TimelineSemaphore(TimelineSemaphore&& other) noexcept;
  TimelineSemaphore& operator=(TimelineSemaphore&& other) noexcept;
  TimelineSemaphore(const TimelineSemaphore&) = delete;
  TimelineSemaphore& operator=(const TimelineSemaphore&) = delete;
  ~TimelineSemaphore();

  VkSemaphore handle() const { return semaphore_; }
  TimelinePoint at(std::uint64_t value) const { return {.semaphore = semaphore_, .value = value}; }

  // Value reached at this moment (vkGetSemaphoreCounterValue): a check, not a wait.
  std::expected<std::uint64_t, Refusal> value() const;

  // Signal from the host (vkSignalSemaphore): value must exceed the current value.
  Done signal(std::uint64_t value);

 private:
  TimelineSemaphore(const VkContext* context, VkSemaphore semaphore)
      : context_(context), fn_(&context->fn()), device_(context->device()), semaphore_(semaphore) {}
  void destroy();

  const VkContext* context_ = nullptr;  // under a stuck GPU, the semaphore stays in place
  const DeviceFunctions* fn_ = nullptr;
  VkDevice device_ = VK_NULL_HANDLE;
  VkSemaphore semaphore_ = VK_NULL_HANDLE;
};

}  // namespace kirari::gpu::vk
