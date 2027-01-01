// Capabilities of a Vulkan device for compute: identity, enabled features, subgroups and limits. The context
// reads them at creation or adoption, and logs them.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "gpu/vulkan/compute/functions.h"
#include "gpu/vulkan/compute/vulkan.h"

namespace kirari::gpu::vk {

// Optional compute features: available on the device, or enabled on the VkDevice.
struct Features {
  bool timeline_semaphore = false;    // mandatory: submission and wait by value
  bool storage_buffer_16bit = false;  // "_f16" variants of the kernels (float16_t tensors)
  bool shader_float16 = false;        // fp16 compute (networks)
  bool shader_int16 = false;
  bool shader_int8 = false;
  // VK_KHR_shader_integer_dot_product / Vulkan 1.3 shaderIntegerDotProduct (4x s8->s32 dot products).
  bool integer_dot_product = false;
  // The kernels that reach their buffers by address (GL_EXT_buffer_reference): address_of, buffer.h. They
  // count on these addresses in 64-bit integers: with shaderInt64, or not at all.
  bool buffer_device_address = false;
  bool subgroup_size_control = false;   // Vulkan 1.3
  bool compute_full_subgroups = false;  // Vulkan 1.3
  bool vulkan_memory_model = false;     // required by the cooperative matrix shaders
  // With the memory model enabled, any Device scope (atomics of block_diff, flow_max) requires this feature:
  // the two go together, or neither.
  bool vulkan_memory_model_device_scope = false;
  bool cooperative_matrix = false;  // VK_KHR_cooperative_matrix (matrix units)
  // VK_VALVE_shader_mixed_float_dot_product: two float16 products added to a float sum in one instruction
  // (v_dot2_f32_f16 of RDNA 2 and later), net_conv_tiled_dot2_f16.
  bool mixed_float_dot = false;
  // VK_EXT_shader_atomic_float: atomic float addition on storage buffers (GMFSS splat, gmfss_splat_atomic).
  bool buffer_float32_atomic_add = false;
};

// PCI address of a device (VK_EXT_pci_bus_info).
struct PciAddress {
  std::uint32_t domain = 0;
  std::uint32_t bus = 0;
  std::uint32_t device = 0;
  std::uint32_t function = 0;
  bool operator==(const PciAddress&) const = default;
};

struct DeviceCaps {
  std::string device_name;
  std::string driver_name;  // VkPhysicalDeviceDriverProperties
  std::string driver_info;
  std::uint32_t api_version = 0;  // effective version: the smaller of the instance's and the device's
  std::uint32_t driver_version = 0;
  std::uint32_t vendor_id = 0;
  std::uint32_t device_id = 0;
  VkPhysicalDeviceType type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
  DeviceUuid uuid{};
  DeviceUuid pipeline_cache_uuid{};  // the one the driver writes into the header of its pipeline cache
  std::optional<PciAddress> pci;     // without VK_EXT_pci_bus_info (lavapipe, KosmicKrisp): absent
  Features enabled;
  // Subgroup size in compute (Vulkan 1.1); 0 if compute has no access to them.
  std::uint32_t subgroup_size = 0;
  // Sizes a compute pipeline can count on (Vulkan 1.3, subgroup size control: AMD 32 or 64, Intel 8 to 32),
  // the device's own if it has a single one (Vega, NVIDIA); 0 if compute can require none among several.
  std::uint32_t min_subgroup_size = 0;
  std::uint32_t max_subgroup_size = 0;
  bool subgroup_shuffle = false;  // subgroupShuffle in compute (VK_SUBGROUP_FEATURE_SHUFFLE_BIT)
  // Limits useful to the kernels.
  std::uint32_t max_push_constants = 0;
  std::uint32_t max_workgroup_invocations = 0;
  std::array<std::uint32_t, 3> max_workgroup_count{};
  std::uint32_t max_shared_memory = 0;
  std::uint32_t max_storage_buffer_range = 0;
  VkDeviceSize min_storage_buffer_alignment = 0;
  std::uint32_t max_image_dimension_2d = 0;
  // Compute units of a Radeon, streaming multiprocessors of a GeForce; 0 when the driver does not say.
  std::uint32_t compute_units = 0;
  // Images that a kernel can bind: sampled, each with its sampler, and stored. Vulkan guarantees 16 and 4.
  std::uint32_t max_sampled_images = 0;
  std::uint32_t max_stored_images = 0;
  // A module may ask for its float16 results to be rounded to the nearest value (spirv_rounding.h).
  bool float16_to_nearest = false;
  // Present on the device, without being enabled by the base.
  bool cooperative_matrix = false;      // VK_KHR_cooperative_matrix
  std::vector<std::string> extensions;  // extensions enabled on the VkDevice
};

// Properties of a device (nothing is enabled: enabled stays empty), for an instance of version instance_api.
DeviceCaps probe_device(const InstanceFunctions& fn, VkPhysicalDevice device, std::uint32_t instance_api);

// Optional features available on the device.
Features available_features(const InstanceFunctions& fn, VkPhysicalDevice device, std::uint32_t api_version);

// Enabled features, read from the VkPhysicalDeviceFeatures2 chain passed to vkCreateDevice
// (pl_vulkan.features for example); nullptr: nothing optional.
Features features_from_chain(const VkPhysicalDeviceFeatures2* chain);

// Is the extension in the device's list?
bool has_extension(std::span<const VkExtensionProperties> extensions, const char* name);
std::vector<VkExtensionProperties> device_extensions(const InstanceFunctions& fn, VkPhysicalDevice device);

// "llvmpipe (Mesa 25.2.8), Vulkan 1.3, device 10005:0000, timeline, 16-bit storage…": the report of the
// capabilities found, one line.
std::string describe(const DeviceCaps& caps);

// "10de:2782": the vendor and the model, like lspci -n. What a log says of a card: its UUID, which an NVIDIA
// card has to itself, would name the machine on the public page where the log is pasted.
std::string model_text(const DeviceCaps& caps);

// "0000:03:00.0": domain, bus, device and function, like lspci -D.
std::string pci_text(const PciAddress& pci);

}  // namespace kirari::gpu::vk
