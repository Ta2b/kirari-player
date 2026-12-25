// Capabilities of a device read through dummy Vulkan functions: the property chain depends on the API version
// only for the subgroup size, not for the PCI address.
#include "gpu/vulkan/compute/caps.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "gpu/vulkan/compute/functions.h"

using namespace kirari::gpu::vk;

namespace {

std::uint32_t g_fake_api = VK_API_VERSION_1_2;
std::vector<const char*> g_fake_extensions{VK_EXT_PCI_BUS_INFO_EXTENSION_NAME};

VKAPI_ATTR void VKAPI_CALL fake_properties(VkPhysicalDevice, VkPhysicalDeviceProperties* out) {
  *out = {};
  out->apiVersion = g_fake_api;
  std::strncpy(static_cast<char*>(out->deviceName), "fake device", VK_MAX_PHYSICAL_DEVICE_NAME_SIZE - 1);
}

VKAPI_ATTR VkResult VKAPI_CALL fake_extensions(VkPhysicalDevice, const char*, std::uint32_t* count,
                                               VkExtensionProperties* out) {
  *count = static_cast<std::uint32_t>(g_fake_extensions.size());
  if (out == nullptr) return VK_SUCCESS;
  for (const char* const name : g_fake_extensions) {
    *out = {};
    std::strncpy(static_cast<char*>(out->extensionName), name, VK_MAX_EXTENSION_NAME_SIZE - 1);
    ++out;
  }
  return VK_SUCCESS;
}

// Only fills the structures the chain contains: a missing structure stays at zero, as on a driver that does
// not know it.
VKAPI_ATTR void VKAPI_CALL fake_properties2(VkPhysicalDevice, VkPhysicalDeviceProperties2* out) {
  for (auto* link = static_cast<VkBaseOutStructure*>(out->pNext); link != nullptr; link = link->pNext) {
    if (link->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT) {
      auto* pci = reinterpret_cast<VkPhysicalDevicePCIBusInfoPropertiesEXT*>(link);
      pci->pciDomain = 0;
      pci->pciBus = 0x2b;
      pci->pciDevice = 0;
      pci->pciFunction = 0;
    } else if (link->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD) {
      auto* chip = reinterpret_cast<VkPhysicalDeviceShaderCorePropertiesAMD*>(link);
      chip->shaderEngineCount = 4;
      chip->shaderArraysPerEngineCount = 2;
      chip->computeUnitsPerShaderArray = 10;
    } else if (link->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_2_AMD) {
      reinterpret_cast<VkPhysicalDeviceShaderCoreProperties2AMD*>(link)->activeComputeUnitCount = 72;
    } else if (link->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV) {
      reinterpret_cast<VkPhysicalDeviceShaderSMBuiltinsPropertiesNV*>(link)->shaderSMCount = 46;
    }
  }
}

InstanceFunctions fake_functions() {
  InstanceFunctions fn{};
  fn.vkGetPhysicalDeviceProperties = fake_properties;
  fn.vkEnumerateDeviceExtensionProperties = fake_extensions;
  fn.vkGetPhysicalDeviceProperties2 = fake_properties2;
  return fn;
}

}  // namespace

TEST_CASE("Capabilities: the PCI address is read on a 1.2 API too", "[vk_compute][caps][no_device]") {
  // Without API 1.3, the PCI structure was not chained and matching by address failed.
  const InstanceFunctions fn = fake_functions();
  for (const std::uint32_t api : {VK_API_VERSION_1_2, VK_API_VERSION_1_3}) {
    g_fake_api = api;
    const DeviceCaps caps = probe_device(fn, VK_NULL_HANDLE, api);
    INFO("API " << VK_API_VERSION_MINOR(api));
    REQUIRE(caps.pci.has_value());
    CHECK(caps.pci->bus == 0x2b);
  }
}

TEST_CASE("Capabilities: the compute units come from the extension of the vendor",
          "[vk_compute][caps][no_device]") {
  const InstanceFunctions fn = fake_functions();
  const auto units = [&](std::vector<const char*> extensions) {
    g_fake_extensions.swap(extensions);
    const DeviceCaps caps = probe_device(fn, VK_NULL_HANDLE, VK_API_VERSION_1_3);
    g_fake_extensions.swap(extensions);
    CHECK(describe(caps).contains("compute units") == (caps.compute_units != 0));
    return caps.compute_units;
  };
  CHECK(units({}) == 0);
  CHECK(units({VK_AMD_SHADER_CORE_PROPERTIES_EXTENSION_NAME}) == 80);
  // A chip of which some are out of service.
  CHECK(units({VK_AMD_SHADER_CORE_PROPERTIES_EXTENSION_NAME,
               VK_AMD_SHADER_CORE_PROPERTIES_2_EXTENSION_NAME}) == 72);
  CHECK(units({VK_NV_SHADER_SM_BUILTINS_EXTENSION_NAME}) == 46);
}

// The capabilities line says what the VkDevice has enabled, and reports an extension that is present but
// inactive.
TEST_CASE("Capabilities: describe tells present, enabled or not enabled cooperative matrices apart",
          "[vk_compute][caps][no_device]") {
  DeviceCaps caps;
  caps.device_name = "trial";
  CHECK(describe(caps).find("matrices") == std::string::npos);
  caps.cooperative_matrix = true;  // the device offers them
  const std::string present = describe(caps);
  CHECK(present.find("NOT enabled") != std::string::npos);
  caps.enabled.cooperative_matrix = true;
  caps.enabled.vulkan_memory_model = true;
  const std::string active = describe(caps);
  CHECK(active.find("NOT enabled") == std::string::npos);
  CHECK(active.find("cooperative matrices enabled") != std::string::npos);
  CHECK(active.find("memory model") != std::string::npos);
}

TEST_CASE("Capabilities: paired float16 products are read in the enabled chain and in the log",
          "[vk_compute][caps][no_device]") {
  // Like VkContext::adopt: the chain that libplacebo enabled, with the structure of
  // VK_VALVE_shader_mixed_float_dot_product (Target::f16_dot2).
  VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE dot{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE};
  VkPhysicalDeviceFeatures2 chain{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &dot};
  CHECK_FALSE(features_from_chain(&chain).mixed_float_dot);
  dot.shaderMixedFloatDotProductFloat16AccFloat16 = VK_TRUE;  // float16 sums: not those of the kernel
  CHECK_FALSE(features_from_chain(&chain).mixed_float_dot);
  dot.shaderMixedFloatDotProductFloat16AccFloat32 = VK_TRUE;
  DeviceCaps caps;
  caps.device_name = "trial";
  CHECK(describe(caps).find("paired float16") == std::string::npos);
  caps.enabled = features_from_chain(&chain);
  CHECK(caps.enabled.mixed_float_dot);
  CHECK(describe(caps).find("paired float16 products") != std::string::npos);
}

TEST_CASE("Capabilities: buffer addresses only with the 64-bit integers that the shaders count them in",
          "[vk_compute][caps][no_device]") {
  VkPhysicalDeviceVulkan12Features v12{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
                                       .bufferDeviceAddress = VK_TRUE};
  VkPhysicalDeviceFeatures2 chain{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &v12};
  CHECK_FALSE(features_from_chain(&chain).buffer_device_address);
  chain.features.shaderInt64 = VK_TRUE;
  CHECK(features_from_chain(&chain).buffer_device_address);
}
