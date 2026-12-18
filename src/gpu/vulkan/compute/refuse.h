// Named refusals of the Vulkan base: each failing VkResult becomes a Refusal that cites the call.
#pragma once

#include <expected>
#include <string>
#include <string_view>
#include <utility>

#include "core/types.h"
#include "gpu/vulkan/compute/vulkan.h"

namespace kirari::gpu::vk {

// Result of an operation that returns nothing other than a success or a refusal.
using Done = std::expected<void, Refusal>;

// Name of the enumerator, "VK_ERROR_DEVICE_LOST"; "VkResult(n)" if it is unknown.
std::string result_name(VkResult result);

// VK_SUCCESS passes. Exhausted memory (host or device, descriptor pool) becomes GpuMemoryExhausted; a lost
// device, DeviceLost; any other result, VulkanCallFailed. The detail: "call: result".
Done check(VkResult result, std::string_view call);

}  // namespace kirari::gpu::vk
