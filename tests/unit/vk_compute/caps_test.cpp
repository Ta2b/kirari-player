// Capacités d'un appareil lues sur des fonctions Vulkan factices : la chaîne de propriétés ne dépend de la
// version de l'API que pour la taille des sous-groupes, pas pour l'adresse PCI.
#include "gpu/vulkan/compute/caps.h"

#include <cstdint>
#include <cstring>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include "gpu/vulkan/compute/functions.h"

using namespace kirari::gpu::vk;

namespace {

std::uint32_t g_fake_api = VK_API_VERSION_1_2;

VKAPI_ATTR void VKAPI_CALL fake_properties(VkPhysicalDevice, VkPhysicalDeviceProperties* out) {
  *out = {};
  out->apiVersion = g_fake_api;
  std::strncpy(static_cast<char*>(out->deviceName), "faux appareil", VK_MAX_PHYSICAL_DEVICE_NAME_SIZE - 1);
}

VKAPI_ATTR VkResult VKAPI_CALL fake_extensions(VkPhysicalDevice, const char*, std::uint32_t* count,
                                               VkExtensionProperties* out) {
  *count = 1;
  if (out != nullptr) {
    out[0] = {};
    std::strncpy(static_cast<char*>(out[0].extensionName), VK_EXT_PCI_BUS_INFO_EXTENSION_NAME,
                 VK_MAX_EXTENSION_NAME_SIZE - 1);
  }
  return VK_SUCCESS;
}

// Remplit seulement les structures que la chaîne contient : une structure absente reste à zéro, comme sur un
// pilote qui ne la connaît pas.
VKAPI_ATTR void VKAPI_CALL fake_properties2(VkPhysicalDevice, VkPhysicalDeviceProperties2* out) {
  for (auto* link = static_cast<VkBaseOutStructure*>(out->pNext); link != nullptr; link = link->pNext) {
    if (link->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT) {
      auto* pci = reinterpret_cast<VkPhysicalDevicePCIBusInfoPropertiesEXT*>(link);
      pci->pciDomain = 0;
      pci->pciBus = 0x2b;
      pci->pciDevice = 0;
      pci->pciFunction = 0;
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

TEST_CASE("Capacités : l'adresse PCI se lit aussi sur une API 1.2", "[vk_compute][caps]") {
  // B49-03 : sans l'API 1.3, la structure PCI n'était pas chaînée et l'appariement par adresse échouait.
  const InstanceFunctions fn = fake_functions();
  for (const std::uint32_t api : {VK_API_VERSION_1_2, VK_API_VERSION_1_3}) {
    g_fake_api = api;
    const DeviceCaps caps = probe_device(fn, VK_NULL_HANDLE, api);
    INFO("API " << VK_API_VERSION_MINOR(api));
    REQUIRE(caps.pci.has_value());
    CHECK(caps.pci->bus == 0x2b);
  }
}

// C49-06 : la ligne des capacités dit ce que le VkDevice a activé, et signale une extension présente mais
// inactive.
TEST_CASE("Capacités : describe distingue les matrices coopératives présentes, activées ou non",
          "[vk_compute][caps]") {
  DeviceCaps caps;
  caps.device_name = "essai";
  CHECK(describe(caps).find("matrices") == std::string::npos);
  caps.cooperative_matrix = true;  // l'appareil les propose
  const std::string present = describe(caps);
  CHECK(present.find("NON activées") != std::string::npos);
  caps.enabled.cooperative_matrix = true;
  caps.enabled.vulkan_memory_model = true;
  const std::string active = describe(caps);
  CHECK(active.find("NON activées") == std::string::npos);
  CHECK(active.find("matrices coopératives activées") != std::string::npos);
  CHECK(active.find("modèle mémoire") != std::string::npos);
  // Les produits dot4 INT8 : dits seulement quand le VkDevice les a activés.
  CHECK(active.find("dot4") == std::string::npos);
  caps.int_dot4_accelerated = true;
  CHECK(describe(caps).find("dot4") == std::string::npos);
  caps.enabled.integer_dot_product = true;
  CHECK(describe(caps).find("produits dot4 INT8 accélérés") != std::string::npos);
}

TEST_CASE("Capacités : les produits float16 par paires se lisent dans la chaîne activée et au journal",
          "[vk_compute][caps]") {
  // Comme VkContext::adopt : la chaîne que libplacebo a activée, avec la structure de
  // VK_VALVE_shader_mixed_float_dot_product (Target::f16_dot2).
  VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE dot{
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE};
  VkPhysicalDeviceFeatures2 chain{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &dot};
  CHECK_FALSE(features_from_chain(&chain).mixed_float_dot);
  dot.shaderMixedFloatDotProductFloat16AccFloat16 = VK_TRUE;  // sommes float16 : pas celles du noyau
  CHECK_FALSE(features_from_chain(&chain).mixed_float_dot);
  dot.shaderMixedFloatDotProductFloat16AccFloat32 = VK_TRUE;
  DeviceCaps caps;
  caps.device_name = "essai";
  CHECK(describe(caps).find("par paires") == std::string::npos);
  caps.enabled = features_from_chain(&chain);
  CHECK(caps.enabled.mixed_float_dot);
  CHECK(describe(caps).find("produits float16 par paires") != std::string::npos);
}
