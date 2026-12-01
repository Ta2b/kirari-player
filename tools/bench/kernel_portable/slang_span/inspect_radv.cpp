// Compilation hors ligne du paquet Slang sur drm-shim, sans tampon ni commande GPU.
#include <filesystem>
#include <fstream>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

#include <vulkan/vulkan.hpp>

#include "../../../../src/gpu/slang/plan.h"
#include "../pipeline_stats.h"

namespace fs = std::filesystem;
namespace {
using U = std::uint32_t;
std::vector<U> spirv(const fs::path& path) {
  const auto size = fs::file_size(path);
  if (size < 20 || size % 4) throw std::runtime_error("taille SPIR-V invalide");
  std::vector<U> words(size / sizeof(U));
  std::ifstream in(path, std::ios::binary);
  if (!in.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(size)) ||
      words.front() != 0x07230203)
    throw std::runtime_error("module SPIR-V illisible");
  return words;
}
void inspect(vk::Device device, vk::PipelineLayout layout, const fs::path& path, const fs::path& dest) {
  auto words = spirv(path);
  auto module = device.createShaderModuleUnique(vk::ShaderModuleCreateInfo({}, words));
  const vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo width(32);
  const vk::PipelineShaderStageCreateInfo stage({}, vk::ShaderStageFlagBits::eCompute, *module, "main",
                                                nullptr, &width);
  const auto flags = vk::PipelineCreateFlagBits::eCaptureStatisticsKHR |
                     vk::PipelineCreateFlagBits::eCaptureInternalRepresentationsKHR;
  auto result = device.createComputePipelineUnique({}, vk::ComputePipelineCreateInfo(flags, stage, layout));
  if (result.result != vk::Result::eSuccess) throw std::runtime_error("compilation refusée");
  std::cout << "shader\t" << path.filename().string() << '\n';
  print_pipeline_stats(device, *result.value, dest / path.stem());
}
void run(const fs::path& dest, std::span<const fs::path> kernels) {
  const vk::ApplicationInfo app("kirari-inspect-radv", 1, nullptr, 0, VK_API_VERSION_1_3);
  auto instance = vk::createInstanceUnique(vk::InstanceCreateInfo({}, &app));
  const auto devices = instance->enumeratePhysicalDevices();
  if (devices.size() != 1) throw std::runtime_error("isoler l'ICD RADV drm-shim");
  const auto physical = devices[0];
  using Subgroup = vk::PhysicalDeviceSubgroupSizeControlProperties;
  auto props = physical.getProperties2<vk::PhysicalDeviceProperties2, Subgroup>();
  const auto& limits = props.get<Subgroup>();
  std::string name = props.get<vk::PhysicalDeviceProperties2>().properties.deviceName.data();
  if (name.find("RADV STRIX1") == std::string::npos)
    throw std::runtime_error("profil STRIX1 attendu, reçu " + name);
  if (limits.minSubgroupSize > 32 || limits.maxSubgroupSize < 32 ||
      !(limits.requiredSubgroupSizeStages & vk::ShaderStageFlagBits::eCompute))
    throw std::runtime_error("la cible ne permet pas de demander des vagues de 32");
  const auto queue = physical.getQueueFamilyProperties();
  U family = 0;
  while (family < queue.size() && !(queue[family].queueFlags & vk::QueueFlagBits::eCompute)) ++family;
  if (family == queue.size()) throw std::runtime_error("famille compute absente");
  const float priority = 1.f;
  const vk::DeviceQueueCreateInfo queueInfo({}, family, 1, &priority);
  const std::array extensions{VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME,
                              VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME};
  vk::PhysicalDeviceCooperativeMatrixFeaturesKHR coop(true);
  vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR stats(true, &coop);
  vk::PhysicalDeviceVulkan13Features f13;
  f13.setSubgroupSizeControl(true).setPNext(&stats);
  vk::PhysicalDeviceVulkan12Features f12;
  f12.setShaderFloat16(true).setVulkanMemoryModel(true).setVulkanMemoryModelDeviceScope(true).setPNext(&f13);
  vk::PhysicalDeviceVulkan11Features f11;
  f11.setStorageBuffer16BitAccess(true).setUniformAndStorageBuffer16BitAccess(true).setPNext(&f12);
  auto device =
      physical.createDeviceUnique(vk::DeviceCreateInfo({}, queueInfo, {}, extensions).setPNext(&f11));
  std::array<vk::DescriptorSetLayoutBinding, 8> bindings;
  for (U i = 0; i < bindings.size(); ++i)
    bindings[i] = vk::DescriptorSetLayoutBinding(i, vk::DescriptorType::eStorageBuffer, 1,
                                                 vk::ShaderStageFlagBits::eCompute);
  auto set = device->createDescriptorSetLayoutUnique(vk::DescriptorSetLayoutCreateInfo({}, bindings));
  const vk::PushConstantRange range(vk::ShaderStageFlagBits::eCompute, 0, 8);
  auto layout = device->createPipelineLayoutUnique(vk::PipelineLayoutCreateInfo({}, *set, range));
  std::cout << "device\t" << name << '\n';
  for (const auto& kernel : kernels) inspect(*device, *layout, kernel, dest);
}
}  // namespace
int main(int argc, char** argv) {
  try {
    std::vector<fs::path> kernels;
    if (argc >= 4 && std::string_view(argv[1]) == "--shaders") {
      for (int i = 3; i < argc; ++i) kernels.emplace_back(argv[i]);
    } else if (argc == 3) {
      const auto plan = c64::balanced::load_plan(argv[1]);
      for (const auto& [_, kernel] : plan.kernels) kernels.push_back(kernel.file);
    } else {
      throw std::runtime_error("Usage : inspect-radv PAQUET DESTINATION ou --shaders DESTINATION SPIR-V...");
    }
    run(argv[2], kernels);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
