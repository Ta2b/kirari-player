#include "gpu/vulkan/compute/caps.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <iterator>
#include <string_view>
#include <utility>
#include <vector>

namespace kirari::gpu::vk {
namespace {

bool yes(VkBool32 value) {
  return value == VK_TRUE;
}

// Text of a fixed-size array, up to the first zero.
std::string text(const char* chars, std::size_t capacity) {
  const std::string_view all(chars, capacity);
  return std::string(all.substr(0, all.find('\0')));
}

std::string version_text(std::uint32_t version) {
  return std::format("{}.{}", VK_API_VERSION_MAJOR(version), VK_API_VERSION_MINOR(version));
}

// Vulkan 1.2 features.
void read_v12(const VkPhysicalDeviceVulkan12Features& v12, Features& f) {
  f.timeline_semaphore = f.timeline_semaphore || yes(v12.timelineSemaphore);
  f.shader_float16 = f.shader_float16 || yes(v12.shaderFloat16);
  f.shader_int8 = f.shader_int8 || yes(v12.shaderInt8);
  f.buffer_device_address = f.buffer_device_address || yes(v12.bufferDeviceAddress);
  f.vulkan_memory_model = f.vulkan_memory_model || yes(v12.vulkanMemoryModel);
  f.vulkan_memory_model_device_scope =
      f.vulkan_memory_model_device_scope || yes(v12.vulkanMemoryModelDeviceScope);
}

// Features read from a structure of the chain; the other structures are ignored.
void read_link(const VkBaseInStructure& link, Features& f) {
  switch (link.sType) {
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES: {
      const auto& v11 = reinterpret_cast<const VkPhysicalDeviceVulkan11Features&>(link);
      f.storage_buffer_16bit = f.storage_buffer_16bit || yes(v11.storageBuffer16BitAccess);
      break;
    }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES:
      read_v12(reinterpret_cast<const VkPhysicalDeviceVulkan12Features&>(link), f);
      break;
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES: {
      const auto& model = reinterpret_cast<const VkPhysicalDeviceVulkanMemoryModelFeatures&>(link);
      f.vulkan_memory_model = f.vulkan_memory_model || yes(model.vulkanMemoryModel);
      f.vulkan_memory_model_device_scope =
          f.vulkan_memory_model_device_scope || yes(model.vulkanMemoryModelDeviceScope);
      break;
    }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR: {
      const auto& matrix = reinterpret_cast<const VkPhysicalDeviceCooperativeMatrixFeaturesKHR&>(link);
      f.cooperative_matrix = f.cooperative_matrix || yes(matrix.cooperativeMatrix);
      break;
    }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES: {
      const auto& v13 = reinterpret_cast<const VkPhysicalDeviceVulkan13Features&>(link);
      f.subgroup_size_control = f.subgroup_size_control || yes(v13.subgroupSizeControl);
      f.compute_full_subgroups = f.compute_full_subgroups || yes(v13.computeFullSubgroups);
      f.integer_dot_product = f.integer_dot_product || yes(v13.shaderIntegerDotProduct);
      break;
    }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR: {
      const auto& idot =
          reinterpret_cast<const VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR&>(link);
      f.integer_dot_product = f.integer_dot_product || yes(idot.shaderIntegerDotProduct);
      break;
    }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES: {
      const auto& timeline = reinterpret_cast<const VkPhysicalDeviceTimelineSemaphoreFeatures&>(link);
      f.timeline_semaphore = f.timeline_semaphore || yes(timeline.timelineSemaphore);
      break;
    }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: {
      const auto& storage = reinterpret_cast<const VkPhysicalDevice16BitStorageFeatures&>(link);
      f.storage_buffer_16bit = f.storage_buffer_16bit || yes(storage.storageBuffer16BitAccess);
      break;
    }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE: {
      const auto& dot =
          reinterpret_cast<const VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE&>(link);
      f.mixed_float_dot = f.mixed_float_dot || yes(dot.shaderMixedFloatDotProductFloat16AccFloat32);
      break;
    }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT: {
      const auto& atomic = reinterpret_cast<const VkPhysicalDeviceShaderAtomicFloatFeaturesEXT&>(link);
      f.buffer_float32_atomic_add = f.buffer_float32_atomic_add || yes(atomic.shaderBufferFloat32AtomicAdd);
      break;
    }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: {
      const auto& float16 = reinterpret_cast<const VkPhysicalDeviceShaderFloat16Int8Features&>(link);
      f.shader_float16 = f.shader_float16 || yes(float16.shaderFloat16);
      f.shader_int8 = f.shader_int8 || yes(float16.shaderInt8);
      break;
    }
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES: {
      const auto& address = reinterpret_cast<const VkPhysicalDeviceBufferDeviceAddressFeatures&>(link);
      f.buffer_device_address = f.buffer_device_address || yes(address.bufferDeviceAddress);
      break;
    }
    default:
      break;
  }
}

// DeviceCaps::compute_units: the count of the units in service, otherwise that of the whole chip.
std::uint32_t compute_units(const InstanceFunctions& fn, VkPhysicalDevice device,
                            std::span<const VkExtensionProperties> extensions) {
  VkPhysicalDeviceShaderCorePropertiesAMD chip{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD};
  VkPhysicalDeviceShaderCoreProperties2AMD active{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_2_AMD};
  VkPhysicalDeviceShaderSMBuiltinsPropertiesNV geforce{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV};
  VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
  const auto chain = [&](auto& link, const char* extension) {
    if (has_extension(extensions, extension)) link.pNext = std::exchange(properties.pNext, &link);
  };
  chain(chip, VK_AMD_SHADER_CORE_PROPERTIES_EXTENSION_NAME);
  chain(active, VK_AMD_SHADER_CORE_PROPERTIES_2_EXTENSION_NAME);
  chain(geforce, VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME);
  if (properties.pNext == nullptr) return 0;
  fn.vkGetPhysicalDeviceProperties2(device, &properties);
  if (geforce.shaderSMCount != 0) return geforce.shaderSMCount;
  if (active.activeComputeUnitCount != 0) return active.activeComputeUnitCount;
  return chip.shaderEngineCount * chip.shaderArraysPerEngineCount * chip.computeUnitsPerShaderArray;
}

}  // namespace

std::vector<VkExtensionProperties> device_extensions(const InstanceFunctions& fn, VkPhysicalDevice device) {
  std::uint32_t count = 0;
  if (fn.vkEnumerateDeviceExtensionProperties(device, nullptr, &count, nullptr) != VK_SUCCESS) return {};
  std::vector<VkExtensionProperties> extensions(count);
  if (fn.vkEnumerateDeviceExtensionProperties(device, nullptr, &count, extensions.data()) != VK_SUCCESS) {
    return {};
  }
  extensions.resize(count);
  return extensions;
}

bool has_extension(std::span<const VkExtensionProperties> extensions, const char* name) {
  return std::ranges::any_of(extensions, [name](const VkExtensionProperties& e) {
    return std::strncmp(e.extensionName, name, VK_MAX_EXTENSION_NAME_SIZE) == 0;
  });
}

DeviceCaps probe_device(const InstanceFunctions& fn, VkPhysicalDevice device, std::uint32_t instance_api) {
  VkPhysicalDeviceProperties base{};
  fn.vkGetPhysicalDeviceProperties(device, &base);
  const std::uint32_t api = std::min(instance_api, base.apiVersion);

  const std::vector<VkExtensionProperties> extensions = device_extensions(fn, device);
  // An extension's structure only enters the chain if the device has the extension.
  VkPhysicalDevicePCIBusInfoPropertiesEXT pci{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
  const bool has_pci = has_extension(extensions, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);
  VkPhysicalDeviceSubgroupSizeControlProperties sizes{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
  // The PCI address does not depend on API 1.3, only the subgroup size does: on a 1.2 loader or device, `pci`
  // stays in the chain.
  VkPhysicalDeviceDriverProperties driver{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
                                          .pNext = has_pci ? &pci : nullptr};
  if (api >= VK_API_VERSION_1_3) {
    sizes.pNext = driver.pNext;
    driver.pNext = &sizes;
  }
  VkPhysicalDeviceFloatControlsProperties floats{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES, .pNext = &driver};
  VkPhysicalDeviceSubgroupProperties subgroup{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
                                              .pNext = &floats};
  VkPhysicalDeviceIDProperties ids{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES,
                                   .pNext = &subgroup};
  VkPhysicalDeviceProperties2 properties{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                         .pNext = &ids};
  fn.vkGetPhysicalDeviceProperties2(device, &properties);

  const VkPhysicalDeviceLimits& limits = base.limits;
  DeviceCaps caps{
      .device_name = text(base.deviceName, VK_MAX_PHYSICAL_DEVICE_NAME_SIZE),
      .driver_name = text(driver.driverName, VK_MAX_DRIVER_NAME_SIZE),
      .driver_info = text(driver.driverInfo, VK_MAX_DRIVER_INFO_SIZE),
      .api_version = api,
      .driver_version = base.driverVersion,
      .vendor_id = base.vendorID,
      .device_id = base.deviceID,
      .type = base.deviceType,
      .max_push_constants = limits.maxPushConstantsSize,
      .max_workgroup_invocations = limits.maxComputeWorkGroupInvocations,
      .max_workgroup_count = {limits.maxComputeWorkGroupCount[0], limits.maxComputeWorkGroupCount[1],
                              limits.maxComputeWorkGroupCount[2]},
      .max_shared_memory = limits.maxComputeSharedMemorySize,
      .max_storage_buffer_range = limits.maxStorageBufferRange,
      .min_storage_buffer_alignment = limits.minStorageBufferOffsetAlignment,
      .max_image_dimension_2d = limits.maxImageDimension2D,
      .compute_units = compute_units(fn, device, extensions),
      .max_sampled_images =
          std::min(limits.maxPerStageDescriptorSampledImages, limits.maxPerStageDescriptorSamplers),
      .max_stored_images = limits.maxPerStageDescriptorStorageImages,
      .float16_to_nearest = yes(floats.shaderRoundingModeRTEFloat16),
  };
  std::copy(std::begin(ids.deviceUUID), std::end(ids.deviceUUID), caps.uuid.begin());
  std::copy(std::begin(base.pipelineCacheUUID), std::end(base.pipelineCacheUUID),
            caps.pipeline_cache_uuid.begin());
  if (has_pci) {
    caps.pci = PciAddress{
        .domain = pci.pciDomain, .bus = pci.pciBus, .device = pci.pciDevice, .function = pci.pciFunction};
  }
  if ((subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0) {
    caps.subgroup_size = subgroup.subgroupSize;
    caps.subgroup_shuffle = (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) != 0;
  }
  // A device with a single size gives it without being asked: RADV lets no stage of a Vega require its 64.
  const bool single = caps.subgroup_size != 0 && sizes.minSubgroupSize == caps.subgroup_size &&
                      sizes.maxSubgroupSize == caps.subgroup_size;
  if (single || (sizes.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0) {
    caps.min_subgroup_size = sizes.minSubgroupSize;
    caps.max_subgroup_size = sizes.maxSubgroupSize;
  }
  caps.cooperative_matrix = has_extension(extensions, "VK_KHR_cooperative_matrix");
  return caps;
}

Features available_features(const InstanceFunctions& fn, VkPhysicalDevice device, std::uint32_t api_version) {
  VkPhysicalDeviceVulkan13Features v13{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceVulkan12Features v12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceVulkan11Features v11{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
                                       .pNext = &v12};
  if (api_version >= VK_API_VERSION_1_3) v12.pNext = &v13;
  // An extension's structure only enters the chain if the device has the extension.
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, .pNext = v12.pNext};
  const std::vector<VkExtensionProperties> extensions = device_extensions(fn, device);
  if (has_extension(extensions, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) v12.pNext = &matrix;
  VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE dot{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE,
      .pNext = v12.pNext};
  if (has_extension(extensions, VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME)) v12.pNext = &dot;
  VkPhysicalDeviceShaderAtomicFloatFeaturesEXT atomic{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT, .pNext = v12.pNext};
  if (has_extension(extensions, VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME)) v12.pNext = &atomic;
  VkPhysicalDeviceShaderIntegerDotProductFeaturesKHR idot{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES_KHR,
      .pNext = v12.pNext};
  if (api_version < VK_API_VERSION_1_3 &&
      has_extension(extensions, VK_KHR_SHADER_INTEGER_DOT_PRODUCT_EXTENSION_NAME))
    v12.pNext = &idot;
  VkPhysicalDeviceFeatures2 all{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v11};
  fn.vkGetPhysicalDeviceFeatures2(device, &all);
  return features_from_chain(&all);
}

Features features_from_chain(const VkPhysicalDeviceFeatures2* chain) {
  Features f;
  if (chain == nullptr) return f;
  f.shader_int16 = yes(chain->features.shaderInt16);
  for (const auto* link = static_cast<const VkBaseInStructure*>(chain->pNext); link != nullptr;
       link = link->pNext) {
    read_link(*link, f);
  }
  f.buffer_device_address = f.buffer_device_address && yes(chain->features.shaderInt64);
  return f;
}

std::string model_text(const DeviceCaps& caps) {
  return std::format("{:04x}:{:04x}", caps.vendor_id, caps.device_id);
}

std::string pci_text(const PciAddress& pci) {
  return std::format("{:04x}:{:02x}:{:02x}.{:x}", pci.domain, pci.bus, pci.device, pci.function);
}

std::string describe(const DeviceCaps& caps) {
  const Features& f = caps.enabled;
  // What the VkDevice has enabled, not what the device offers. An extension that is present but whose feature
  // is not enabled (libplacebo did not ask for cooperativeMatrix) removes the cooperative matrix variants
  // without another line saying so.
  std::string matrices;
  if (f.cooperative_matrix) {
    matrices = ", cooperative matrices enabled";
  } else if (caps.cooperative_matrix) {
    matrices = ", cooperative matrices present but NOT enabled on this VkDevice";
  }
  if (f.vulkan_memory_model) matrices += ", Vulkan memory model";
  if (f.mixed_float_dot) matrices += ", paired float16 products (VALVE)";
  if (f.buffer_float32_atomic_add) matrices += ", atomic float addition";
  if (f.buffer_device_address) matrices += ", buffer addresses";
  const auto flag = [](bool on, const char* name) { return on ? std::format(", {}", name) : std::string{}; };
  return std::format(
      "{} ({} {}), Vulkan {}, device {}{}{}{}{}{}{}{}{}{}{}, subgroups of {}, push {} B, group {} "
      "invocations, "
      "shared {} B, buffer {} B{}{}",
      caps.device_name, caps.driver_name, caps.driver_info, version_text(caps.api_version), model_text(caps),
      caps.pci ? std::format(", PCI {}", pci_text(*caps.pci)) : std::string{},
      flag(f.timeline_semaphore, "timeline"), flag(f.storage_buffer_16bit, "16-bit storage"),
      flag(f.shader_float16, "fp16"), flag(caps.float16_to_nearest, "fp16 rounded to nearest"),
      flag(f.shader_int16, "int16"), flag(f.shader_int8, "int8"),
      flag(f.integer_dot_product, "int8 dot4"),
      flag(f.subgroup_size_control, "subgroup control"), flag(f.compute_full_subgroups, "full subgroups"),
      caps.subgroup_size, caps.max_push_constants, caps.max_workgroup_invocations, caps.max_shared_memory,
      caps.max_storage_buffer_range,
      caps.compute_units != 0 ? std::format(", {} compute units", caps.compute_units) : std::string{},
      matrices);
}

}  // namespace kirari::gpu::vk
