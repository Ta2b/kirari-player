#include "timestamps.h"

#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include <vulkan/vulkan.h>

#include "../../kirari_context_probe.h"

namespace kirari::ncnn_portable {

namespace {

void success(VkResult result, const char* operation) {
  if (result != VK_SUCCESS) throw std::runtime_error(operation);
}

struct Pools {
  VkDevice device;
  VkDescriptorPool descriptors = VK_NULL_HANDLE;
  VkQueryPool timestamps = VK_NULL_HANDLE;
  ~Pools() {
    if (timestamps) vkDestroyQueryPool(device, timestamps, nullptr);
    if (descriptors) vkDestroyDescriptorPool(device, descriptors, nullptr);
  }
};

}  // namespace

void measure_dispatch(const KirariContextProbe& host, void* pipeline_handle, void* layout_handle,
                      void* descriptor_handle, std::span<const TimestampBinding> bindings,
                      std::array<std::uint32_t, 3> groups) {
  constexpr std::uint32_t warmup = 8;
  constexpr std::uint32_t samples = 32;
  const auto& vk = host.render().vulkan.value();
  const auto physical = static_cast<VkPhysicalDevice>(vk.physical_device);
  const auto device = static_cast<VkDevice>(vk.device);
  const auto pipeline = static_cast<VkPipeline>(pipeline_handle);
  const auto layout = static_cast<VkPipelineLayout>(layout_handle);
  const auto descriptor_layout = static_cast<VkDescriptorSetLayout>(descriptor_handle);
  VkPhysicalDeviceProperties props{};
  vkGetPhysicalDeviceProperties(physical, &props);
  std::uint32_t family_count = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, nullptr);
  std::vector<VkQueueFamilyProperties> families(family_count);
  vkGetPhysicalDeviceQueueFamilyProperties(physical, &family_count, families.data());
  const auto valid_bits = families.at(vk.compute.family).timestampValidBits;
  if (valid_bits == 0 || valid_bits > 64 || props.limits.timestampPeriod <= 0 ||
      props.limits.timestampComputeAndGraphics == VK_FALSE)
    throw std::runtime_error("compteur de temps compute Vulkan absent");
  const auto valid_mask =
      valid_bits == 64 ? std::numeric_limits<std::uint64_t>::max() : (std::uint64_t{1} << valid_bits) - 1;

  Pools pools{device};
  const VkDescriptorPoolSize descriptors{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                         static_cast<std::uint32_t>(bindings.size())};
  const VkDescriptorPoolCreateInfo pool_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                                             .maxSets = 1,
                                             .poolSizeCount = 1,
                                             .pPoolSizes = &descriptors};
  success(vkCreateDescriptorPool(device, &pool_info, nullptr, &pools.descriptors), "création du pool B4");
  const VkDescriptorSetAllocateInfo alloc_info{.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                               .descriptorPool = pools.descriptors,
                                               .descriptorSetCount = 1,
                                               .pSetLayouts = &descriptor_layout};
  VkDescriptorSet set = VK_NULL_HANDLE;
  success(vkAllocateDescriptorSets(device, &alloc_info, &set), "allocation du jeu de descripteurs B4");
  std::vector<VkDescriptorBufferInfo> infos(bindings.size());
  std::vector<VkWriteDescriptorSet> writes(bindings.size());
  for (std::size_t i = 0; i < bindings.size(); ++i) {
    infos[i] = {static_cast<VkBuffer>(bindings[i].buffer), bindings[i].offset, bindings[i].range};
    writes[i] = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                 .dstSet = set,
                 .dstBinding = static_cast<std::uint32_t>(i),
                 .descriptorCount = 1,
                 .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                 .pBufferInfo = &infos[i]};
  }
  vkUpdateDescriptorSets(device, static_cast<std::uint32_t>(writes.size()), writes.data(), 0, nullptr);
  const VkQueryPoolCreateInfo query_info{.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                         .queryType = VK_QUERY_TYPE_TIMESTAMP,
                                         .queryCount = 2 * samples};
  success(vkCreateQueryPool(device, &query_info, nullptr, &pools.timestamps), "création du compteur B4");

  const auto record = [&](void* command) {
    const auto cmd = static_cast<VkCommandBuffer>(command);
    vkCmdResetQueryPool(cmd, pools.timestamps, 0, 2 * samples);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
    constexpr auto stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    const VkMemoryBarrier ready{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, stage, 0, 1, &ready, 0, nullptr, 0,
                         nullptr);
    const VkMemoryBarrier repeat{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                 .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                                 .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT};
    for (std::uint32_t i = 0; i < warmup + samples; ++i) {
      if (i >= warmup) vkCmdWriteTimestamp(cmd, stage, pools.timestamps, 2 * (i - warmup));
      vkCmdDispatch(cmd, groups[0], groups[1], groups[2]);
      if (i >= warmup) vkCmdWriteTimestamp(cmd, stage, pools.timestamps, 2 * (i - warmup) + 1);
      vkCmdPipelineBarrier(cmd, stage, stage, 0, 1, &repeat, 0, nullptr, 0, nullptr);
    }
  };
  try {
    host.run_native(record);
  } catch (...) {
    // La sonde possède la file. Un délai dépassé ne libère pas les descripteurs du travail en vol.
    const auto retired = vkDeviceWaitIdle(device);
    if (retired != VK_SUCCESS && retired != VK_ERROR_DEVICE_LOST) std::terminate();
    throw;
  }
  std::array<std::uint64_t, 2 * samples> ticks{};
  success(vkGetQueryPoolResults(device, pools.timestamps, 0, 2 * samples, sizeof(ticks), ticks.data(),
                                sizeof(ticks[0]), VK_QUERY_RESULT_64_BIT),
          "lecture des temps GPU B4");
  std::array<double, samples> milliseconds{};
  std::cout << "dispatch_gpu_ms=";
  for (std::size_t i = 0; i < milliseconds.size(); ++i) {
    const auto elapsed = (ticks[2 * i + 1] - ticks[2 * i]) & valid_mask;
    milliseconds[i] = static_cast<double>(elapsed) * props.limits.timestampPeriod / 1e6;
    std::cout << (i == 0 ? "" : ",") << milliseconds[i];
  }
  std::ranges::sort(milliseconds);
  constexpr auto median = samples / 2;
  constexpr auto p95 = (95 * samples + 99) / 100 - 1;
  std::cout << "\nwarmup=" << warmup << " samples=" << samples << " min_ms=" << milliseconds.front()
            << " median_ms=" << (milliseconds[median - 1] + milliseconds[median]) / 2
            << " p95_ms=" << milliseconds[p95] << " max_ms=" << milliseconds.back() << '\n';
}

}  // namespace kirari::ncnn_portable
