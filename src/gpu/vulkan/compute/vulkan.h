// Vulkan headers without prototypes: no function is linked, each call goes through the tables of functions.h,
// filled from a vkGetInstanceProcAddr. The kirari::vk_compute target defines VK_NO_PROTOTYPES for everyone
// who includes it.
#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <array>
#include <cstdint>

#include <vulkan/vulkan.h>

namespace kirari::gpu::vk {

// UUID of a device (VkPhysicalDeviceIDProperties::deviceUUID), the same type as gpu::DeviceUuid: the backend
// compares it with pl_gpu.uuid to return its DeviceMatch.
using DeviceUuid = std::array<std::uint8_t, VK_UUID_SIZE>;

// Minimum version of the instance and the device: timeline semaphores and 16-bit storage are core in 1.2, as
// for libplacebo (PL_VK_MIN_VERSION). cmake/KirariSpirv.cmake and tools/ci/check-shaders.sh read this line
// for the shaders' target (vulkan1.N): keep its form "kMinApiVersion = VK_API_VERSION_1_N;".
inline constexpr std::uint32_t kMinApiVersion = VK_API_VERSION_1_2;

}  // namespace kirari::gpu::vk
