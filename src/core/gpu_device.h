// GpuDevice: the rendering device as present created it, described for the modules that share it (media for
// Vulkan decoding, gpu and the backends for interop). Part of core_types: standard library only, Vulkan
// handles stay opaque and each module converts them back to the vulkan.h types.
//
// The Vulkan fields follow what libplacebo (pl_vulkan, pl_vulkan_import_params) and FFmpeg
// (AVVulkanDeviceContext) ask for to share a VkDevice: instance, physical device, logical device,
// vkGetInstanceProcAddr, API version, enabled extensions and features, queue families and their lock.
#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace kirari {

enum class GpuApi : std::uint8_t { Vulkan, Cuda, D3d11, Metal };
enum class GpuVendor : std::uint8_t { Nvidia, Amd, Intel, Apple, Other };

// PCI identifiers of the vendors (VkPhysicalDeviceProperties::vendorID, DXGI_ADAPTER_DESC).
namespace pci {
inline constexpr std::uint32_t kNvidia = 0x10DE;
inline constexpr std::uint32_t kAmd = 0x1002;
inline constexpr std::uint32_t kIntel = 0x8086;
inline constexpr std::uint32_t kApple = 0x106B;
}  // namespace pci

constexpr GpuVendor vendor_from_pci(std::uint32_t vendor_id) {
  switch (vendor_id) {
    case pci::kNvidia:
      return GpuVendor::Nvidia;
    case pci::kAmd:
      return GpuVendor::Amd;
    case pci::kIntel:
      return GpuVendor::Intel;
    case pci::kApple:
      return GpuVendor::Apple;
    default:
      return GpuVendor::Other;
  }
}

// VkPhysicalDeviceIDProperties::deviceUUID, cuDeviceGetUuid, pl_gpu.uuid: identical byte for byte for the
// same GPU, which links the CUDA or D3D11 device to the Vulkan device.
using DeviceUuid = std::array<std::uint8_t, 16>;
// Windows: LUID of the adapter (VkPhysicalDeviceIDProperties::deviceLUID, DXGI).
using DeviceLuid = std::array<std::uint8_t, 8>;

// Generic function pointer: PFN_vkGetInstanceProcAddr is stored in it through reinterpret_cast and must be
// converted back to its exact type before the call (a round trip defined by the standard).
using VoidFunction = void (*)();

// Lock of a queue, like pl_vulkan_import_params::lock_queue and AVVulkanDeviceContext::lock_queue: every
// submission on the queue (family, index), whatever the module, happens between lock_queue and unlock_queue,
// with the same context.
using QueueLock = void (*)(void* context, std::uint32_t family, std::uint32_t index);

// VkQueueFlagBits, copied to stay free of vulkan.h.
namespace queue_flags {
inline constexpr std::uint32_t kGraphics = 0x1;
inline constexpr std::uint32_t kCompute = 0x2;
inline constexpr std::uint32_t kTransfer = 0x4;
inline constexpr std::uint32_t kVideoDecode = 0x20;  // VK_QUEUE_VIDEO_DECODE_BIT_KHR
}  // namespace queue_flags

struct QueueFamily {
  std::uint32_t index = 0;       // index of the family in the physical device
  std::uint32_t count = 0;       // queues created in this family
  std::uint32_t flags = 0;       // VkQueueFlags
  std::uint32_t video_caps = 0;  // VkVideoCodecOperationFlagsKHR; 0 without video decoding
};

// A specific queue: its family and its rank in the family.
struct QueueRef {
  std::uint32_t family = 0;
  std::uint32_t index = 0;
};

struct VulkanDevice {
  void* instance = nullptr;                       // VkInstance
  void* physical_device = nullptr;                // VkPhysicalDevice
  void* device = nullptr;                         // VkDevice
  VoidFunction get_instance_proc_addr = nullptr;  // PFN_vkGetInstanceProcAddr
  std::uint32_t api_version = 0;                  // VK_MAKE_API_VERSION of the instance
  std::vector<std::string> instance_extensions;   // enabled at creation
  std::vector<std::string> device_extensions;
  // Enabled VkPhysicalDeviceFeatures2 chain, owned by present for the lifetime of the device.
  const void* enabled_features = nullptr;
  std::vector<QueueFamily> families;  // only those where queues were created
  QueueRef graphics;
  QueueRef compute;
  // Created and free queues that follow compute.index in its family (extra compute lanes, without a lock); 0
  // when their existence is not guaranteed.
  std::uint32_t compute_lanes = 0;
  std::optional<QueueRef> video_decode;  // absent: no shared Vulkan decoding
  QueueLock lock_queue = nullptr;        // nullptr: queues not shared, no lock
  QueueLock unlock_queue = nullptr;
  void* queue_context = nullptr;  // first argument of lock_queue and unlock_queue
};

struct GpuDevice {
  GpuApi api = GpuApi::Vulkan;
  std::uint32_t pci_vendor = 0;  // vendorID; the vendor is deduced from it, never from the name
  std::uint32_t pci_device = 0;  // deviceID
  std::string name;              // "NVIDIA GeForce RTX 4070 Ti"
  DeviceUuid uuid{};
  std::optional<DeviceLuid> luid;      // Windows seulement
  std::string driver_version;          // readable: "580.82.07", "Mesa 25.1.4"
  std::optional<VulkanDevice> vulkan;  // present if and only if api is Vulkan

  GpuVendor vendor() const { return vendor_from_pci(pci_vendor); }
};

}  // namespace kirari
