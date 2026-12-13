#include "gpu/vulkan/compute/caps.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <iterator>
#include <string_view>
#include <vector>

namespace kirari::gpu::vk {
namespace {

bool yes(VkBool32 value) {
  return value == VK_TRUE;
}

// Texte d'un tableau de taille fixe, jusqu'au premier zéro.
std::string text(const char* chars, std::size_t capacity) {
  const std::string_view all(chars, capacity);
  return std::string(all.substr(0, all.find('\0')));
}

std::string version_text(std::uint32_t version) {
  return std::format("{}.{}", VK_API_VERSION_MAJOR(version), VK_API_VERSION_MINOR(version));
}

// Fonctions de Vulkan 1.2.
void read_v12(const VkPhysicalDeviceVulkan12Features& v12, Features& f) {
  f.timeline_semaphore = f.timeline_semaphore || yes(v12.timelineSemaphore);
  f.shader_float16 = f.shader_float16 || yes(v12.shaderFloat16);
  f.shader_int8 = f.shader_int8 || yes(v12.shaderInt8);
  f.vulkan_memory_model = f.vulkan_memory_model || yes(v12.vulkanMemoryModel);
  f.vulkan_memory_model_device_scope =
      f.vulkan_memory_model_device_scope || yes(v12.vulkanMemoryModelDeviceScope);
}

// Fonctions lues dans une structure de la chaîne ; les autres structures sont ignorées.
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
    case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: {
      const auto& float16 = reinterpret_cast<const VkPhysicalDeviceShaderFloat16Int8Features&>(link);
      f.shader_float16 = f.shader_float16 || yes(float16.shaderFloat16);
      f.shader_int8 = f.shader_int8 || yes(float16.shaderInt8);
      break;
    }
    default:
      break;
  }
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
  // La structure d'une extension n'entre dans la chaîne que si l'appareil a l'extension.
  VkPhysicalDevicePCIBusInfoPropertiesEXT pci{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
  const bool has_pci = has_extension(extensions, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);
  VkPhysicalDeviceSubgroupSizeControlProperties sizes{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
  // L'adresse PCI ne dépend pas de l'API 1.3, seule la taille des sous-groupes en dépend (B49-03) : sur un
  // chargeur ou un appareil en 1.2, `pci` reste dans la chaîne.
  VkPhysicalDeviceDriverProperties driver{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
                                          .pNext = has_pci ? &pci : nullptr};
  VkPhysicalDeviceShaderIntegerDotProductProperties dot{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES};
  if (api >= VK_API_VERSION_1_3) {
    dot.pNext = driver.pNext;
    sizes.pNext = &dot;
    driver.pNext = &sizes;
  }
  VkPhysicalDeviceSubgroupProperties subgroup{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
                                              .pNext = &driver};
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
    caps.subgroup_operations = subgroup.supportedOperations;
  }
  if ((sizes.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0) {
    caps.min_subgroup_size = sizes.minSubgroupSize;
    caps.max_subgroup_size = sizes.maxSubgroupSize;
  }
  caps.cooperative_matrix = has_extension(extensions, "VK_KHR_cooperative_matrix");
  caps.int_dot4_accelerated = yes(dot.integerDotProduct4x8BitPackedSignedAccelerated);
  return caps;
}

Features available_features(const InstanceFunctions& fn, VkPhysicalDevice device, std::uint32_t api_version) {
  VkPhysicalDeviceVulkan13Features v13{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  VkPhysicalDeviceVulkan12Features v12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceVulkan11Features v11{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
                                       .pNext = &v12};
  if (api_version >= VK_API_VERSION_1_3) v12.pNext = &v13;
  // La structure d'une extension n'entre dans la chaîne que si l'appareil a l'extension.
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrix{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, .pNext = v12.pNext};
  const std::vector<VkExtensionProperties> extensions = device_extensions(fn, device);
  if (has_extension(extensions, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) v12.pNext = &matrix;
  VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE dot{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE,
      .pNext = v12.pNext};
  if (has_extension(extensions, VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME)) v12.pNext = &dot;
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
  return f;
}

std::string uuid_text(const DeviceUuid& uuid) {
  std::string out;
  for (const std::uint8_t byte : uuid) out += std::format("{:02x}", byte);
  return out;
}

std::string pci_text(const PciAddress& pci) {
  return std::format("{:04x}:{:02x}:{:02x}.{:x}", pci.domain, pci.bus, pci.device, pci.function);
}

std::string describe(const DeviceCaps& caps) {
  const Features& f = caps.enabled;
  // C49-06 : ce que le VkDevice a activé, pas ce que l'appareil propose. Une extension présente dont la
  // fonction n'est pas activée (libplacebo n'a pas demandé cooperativeMatrix) retire les variantes à matrices
  // coopératives sans qu'une autre ligne le dise.
  std::string matrices;
  if (f.cooperative_matrix) {
    matrices = ", matrices coopératives activées";
  } else if (caps.cooperative_matrix) {
    matrices = ", matrices coopératives présentes mais NON activées sur ce VkDevice";
  }
  if (f.vulkan_memory_model) matrices += ", modèle mémoire Vulkan";
  // shaderIntegerDotProduct activé : la condition de la variante dot4_int8 (--vk-int8-dot4) que le journal
  // laisse vérifier sur la carte.
  if (f.integer_dot_product)
    matrices += caps.int_dot4_accelerated ? ", produits dot4 INT8 accélérés" : ", produits dot4 INT8 lents";
  if (f.mixed_float_dot) matrices += ", produits float16 par paires (VALVE)";
  const auto flag = [](bool on, const char* name) { return on ? std::format(", {}", name) : std::string{}; };
  return std::format(
      "{} ({} {}), Vulkan {}, UUID {}{}{}{}{}{}{}{}{}, sous-groupes de {}, push {} o, groupe {} "
      "invocations, "
      "partagée {} o, tampon {} o{}",
      caps.device_name, caps.driver_name, caps.driver_info, version_text(caps.api_version),
      uuid_text(caps.uuid), caps.pci ? std::format(", PCI {}", pci_text(*caps.pci)) : std::string{},
      flag(f.timeline_semaphore, "timeline"), flag(f.storage_buffer_16bit, "stockage 16 bits"),
      flag(f.shader_float16, "fp16"), flag(f.shader_int16, "int16"), flag(f.shader_int8, "int8"),
      flag(f.subgroup_size_control, "contrôle des sous-groupes"),
      flag(f.compute_full_subgroups, "sous-groupes pleins"), caps.subgroup_size, caps.max_push_constants,
      caps.max_workgroup_invocations, caps.max_shared_memory, caps.max_storage_buffer_range, matrices);
}

}  // namespace kirari::gpu::vk
