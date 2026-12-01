// SPDX-License-Identifier: MPL-2.0
#include "gpu/slang/vulkan.h"

#include <cmath>

namespace {
using namespace c64;

void open_device(Device& gpu, std::string_view wanted) {
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
  app.apiVersion = VK_API_VERSION_1_2;
  VkInstanceCreateInfo instance{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
  instance.pApplicationInfo = &app;
  ck(vkCreateInstance(&instance, nullptr, &gpu.instance));
  std::uint32_t count = 0;
  ck(vkEnumeratePhysicalDevices(gpu.instance, &count, nullptr));
  std::vector<VkPhysicalDevice> devices(count);
  ck(vkEnumeratePhysicalDevices(gpu.instance, &count, devices.data()));
  for (auto pd : devices) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(pd, &props);
    if (props.vendorID != 0x10de || props.deviceName != wanted)
      continue;
    require(!gpu.physical, "Nom NVIDIA ambigu");
    gpu.physical = pd;
    gpu.props = props;
  }
  require(gpu.physical && gpu.props.apiVersion >= VK_API_VERSION_1_2,
          "Périphérique NVIDIA Vulkan 1.2 demandé absent");
  require(gpu.props.limits.maxComputeSharedMemorySize >= 32768 &&
              gpu.props.limits.maxComputeWorkGroupInvocations >= 128 &&
              gpu.props.limits.maxComputeWorkGroupSize[0] >= 128,
          "Géométrie de la tuile non supportée");

  vkGetPhysicalDeviceQueueFamilyProperties(gpu.physical, &count, nullptr);
  std::vector<VkQueueFamilyProperties> families(count);
  vkGetPhysicalDeviceQueueFamilyProperties(gpu.physical, &count, families.data());
  const auto compute = std::ranges::find_if(families, [](const auto& family) {
    return family.queueCount && (family.queueFlags & VK_QUEUE_COMPUTE_BIT);
  });
  require(compute != families.end(), "File compute absente");
  gpu.family = static_cast<std::uint32_t>(compute - families.begin());

  VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};
  VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v11};
  vkGetPhysicalDeviceFeatures2(gpu.physical, &features);
  require(features.features.shaderInt64 && features.features.shaderInt16 &&
              v12.shaderInt8 && v11.variablePointersStorageBuffer,
          "Int64, Int16, Int8 et VariablePointersStorageBuffer requis");
  features.features = {};
  features.features.shaderInt64 = VK_TRUE;
  features.features.shaderInt16 = VK_TRUE;
  v12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  v12.shaderInt8 = VK_TRUE;
  v11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};
  v11.variablePointersStorageBuffer = VK_TRUE;
  const float priority = 1.F;
  VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
  queue.queueFamilyIndex = gpu.family;
  queue.queueCount = 1;
  queue.pQueuePriorities = &priority;
  VkDeviceCreateInfo device{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  device.pNext = &features;
  device.queueCreateInfoCount = 1;
  device.pQueueCreateInfos = &queue;
  ck(vkCreateDevice(gpu.physical, &device, nullptr, &gpu.device));
  vkGetDeviceQueue(gpu.device, gpu.family, 0, &gpu.queue);
}

struct Resources {
  VkDevice device;
  VkDescriptorSetLayout descriptor_layout{};
  VkDescriptorPool descriptor_pool{};
  VkPipelineLayout layout{};
  VkPipeline pipeline{};
  VkShaderModule shader{};
  VkCommandPool commands{};
  ~Resources() {
    vkDestroyCommandPool(device, commands, nullptr);
    vkDestroyPipeline(device, pipeline, nullptr);
    vkDestroyShaderModule(device, shader, nullptr);
    vkDestroyPipelineLayout(device, layout, nullptr);
    vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
    vkDestroyDescriptorSetLayout(device, descriptor_layout, nullptr);
  }
};

void copy(VkCommandBuffer cmd, VkBuffer src, VkBuffer dst, VkDeviceSize offset_src,
          VkDeviceSize offset_dst, VkDeviceSize bytes) {
  const VkBufferCopy region{offset_src, offset_dst, bytes};
  vkCmdCopyBuffer(cmd, src, dst, 1, &region);
}

constexpr std::uint32_t poison = 0x7fc00000U;
constexpr VkDeviceSize guard_bytes = 64;
constexpr std::size_t count_values = 2048;

void compare(const std::byte* observed, const Bytes& expected) {
  std::size_t mismatches = 0, guard_mismatches = 0;
  double max_abs = 0;
  for (std::size_t i = 0; i < count_values; ++i) {
    float a, b;
    std::memcpy(&a, observed + 4 * i, 4);
    std::memcpy(&b, expected.data() + 4 * i, 4);
    mismatches += !std::isfinite(a) || std::memcmp(&a, &b, sizeof(a)) != 0;
    if (std::isfinite(a))
      max_abs = std::max(max_abs, std::abs(double(a) - b));
  }
  for (VkDeviceSize i = 0; i < guard_bytes; i += sizeof(poison)) {
    std::uint32_t canary;
    std::memcpy(&canary, observed + expected.size() + i, sizeof(canary));
    guard_mismatches += canary != poison;
  }
  std::cout << "valeurs=" << count_values << " ecarts_bits=" << mismatches
            << " erreur_abs_max=" << max_abs << " ecarts_garde=" << guard_mismatches << '\n';
  require(mismatches == 0 && guard_mismatches == 0, "Parité Vulkan RIFE en échec");
}
}  // namespace

int main(int argc, char** argv) try {
  if (argc != 3 && argc != 4) {
    std::cerr << "Usage : gpu_probe DOSSIER_FIXTURE NOM_GPU_NVIDIA_EXACT [SHADER]\n";
    return argc == 2 && std::string_view(argv[1]) == "--help" ? 0 : 1;
  }
  const fs::path fixtures = argv[1];
  const auto x = read(fixtures / "input.f16");
  const auto w = read(fixtures / "weights.u32");
  const auto expected = read(fixtures / "output.ref.f32");
  const auto push = read(fixtures / "push.u64");
  const auto spv = read(fixtures / (argc == 4 ? argv[3] : "stride1.spv"));
  require(x.size() == 30720 && w.size() == 9216 && expected.size() == 4 * count_values &&
              push.size() == 32 && !spv.empty() && spv.size() % 4 == 0,
          "Dimensions des fixtures inattendues");
  std::vector<std::uint32_t> words(spv.size() / sizeof(std::uint32_t));
  std::memcpy(words.data(), spv.data(), spv.size());

  Device gpu;
  open_device(gpu, argv[2]);
  std::cout << "GPU=" << gpu.props.deviceName << " famille=" << gpu.family
            << " local=128x1x1 partage=32768 BDA=0 dispatch=1x1x1\n" << std::flush;
  Resources r{gpu.device};
  Buffer input(gpu.device), weights(gpu.device), output(gpu.device), stage(gpu.device);
  input.create(gpu, x.size(), false);
  weights.create(gpu, w.size(), false);
  const VkDeviceSize out_bytes = expected.size() + guard_bytes;
  output.create(gpu, out_bytes, false);
  const VkDeviceSize staging_out = x.size() + w.size();
  stage.create(gpu, staging_out + out_bytes, true);
  void* mapped = nullptr;
  ck(vkMapMemory(gpu.device, stage.memory, 0, VK_WHOLE_SIZE, 0, &mapped));
  auto* bytes = static_cast<std::byte*>(mapped);
  std::memcpy(bytes, x.data(), x.size());
  std::memcpy(bytes + x.size(), w.data(), w.size());

  std::array<VkDescriptorSetLayoutBinding, 3> bindings{};
  for (std::uint32_t i = 0; i < bindings.size(); ++i)
    bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
  VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  dl.bindingCount = bindings.size();
  dl.pBindings = bindings.data();
  ck(vkCreateDescriptorSetLayout(gpu.device, &dl, nullptr, &r.descriptor_layout));
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, bindings.size()};
  VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pool.maxSets = 1;
  pool.poolSizeCount = 1;
  pool.pPoolSizes = &ps;
  ck(vkCreateDescriptorPool(gpu.device, &pool, nullptr, &r.descriptor_pool));
  VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  alloc.descriptorPool = r.descriptor_pool;
  alloc.descriptorSetCount = 1;
  alloc.pSetLayouts = &r.descriptor_layout;
  VkDescriptorSet descriptors{};
  ck(vkAllocateDescriptorSets(gpu.device, &alloc, &descriptors));
  const std::array<VkDescriptorBufferInfo, 3> infos{{
      {input.buffer, 0, x.size()}, {weights.buffer, 0, w.size()}, {output.buffer, 0, expected.size()}}};
  std::array<VkWriteDescriptorSet, 3> writes{};
  for (std::uint32_t i = 0; i < writes.size(); ++i) {
    writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, descriptors, i, 0, 1,
                 VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &infos[i], nullptr};
  }
  vkUpdateDescriptorSets(gpu.device, writes.size(), writes.data(), 0, nullptr);

  VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
  VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  layout.setLayoutCount = 1;
  layout.pSetLayouts = &r.descriptor_layout;
  layout.pushConstantRangeCount = 1;
  layout.pPushConstantRanges = &range;
  ck(vkCreatePipelineLayout(gpu.device, &layout, nullptr, &r.layout));
  VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  module.codeSize = spv.size();
  module.pCode = words.data();
  ck(vkCreateShaderModule(gpu.device, &module, nullptr, &r.shader));
  VkComputePipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  pipeline.layout = r.layout;
  pipeline.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                    VK_SHADER_STAGE_COMPUTE_BIT, r.shader, "main", nullptr};
  ck(vkCreateComputePipelines(gpu.device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &r.pipeline));

  VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  cp.queueFamilyIndex = gpu.family;
  ck(vkCreateCommandPool(gpu.device, &cp, nullptr, &r.commands));
  VkCommandBufferAllocateInfo cb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  cb.commandPool = r.commands;
  cb.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cb.commandBufferCount = 1;
  VkCommandBuffer cmd{};
  ck(vkAllocateCommandBuffers(gpu.device, &cb, &cmd));
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  ck(vkBeginCommandBuffer(cmd, &begin));
  copy(cmd, stage.buffer, input.buffer, 0, 0, x.size());
  copy(cmd, stage.buffer, weights.buffer, x.size(), 0, w.size());
  vkCmdFillBuffer(cmd, output.buffer, 0, out_bytes, poison);
  barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r.pipeline);
  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, r.layout, 0, 1, &descriptors, 0, nullptr);
  vkCmdPushConstants(cmd, r.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, push.data());
  vkCmdDispatch(cmd, 1, 1, 1);
  barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
  copy(cmd, output.buffer, stage.buffer, 0, staging_out, out_bytes);
  barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
  ck(vkEndCommandBuffer(cmd));
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;
  ck(vkQueueSubmit(gpu.queue, 1, &submit, VK_NULL_HANDLE));
  ck(vkQueueWaitIdle(gpu.queue));
  compare(bytes + staging_out, expected);
  vkUnmapMemory(gpu.device, stage.memory);
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
