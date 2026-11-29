#include "pipeline_stats.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void check(VkResult r) {
  if (r != VK_SUCCESS)
    throw std::runtime_error("interrogation de l’exécutable Vulkan : " + std::to_string(r));
}
}  // namespace

void print_pipeline_stats(VkDevice device, VkPipeline pipeline, const std::filesystem::path& directory) {
  auto props = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
      vkGetDeviceProcAddr(device, "vkGetPipelineExecutablePropertiesKHR"));
  auto values = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
      vkGetDeviceProcAddr(device, "vkGetPipelineExecutableStatisticsKHR"));
  auto repr = reinterpret_cast<PFN_vkGetPipelineExecutableInternalRepresentationsKHR>(
      vkGetDeviceProcAddr(device, "vkGetPipelineExecutableInternalRepresentationsKHR"));
  if (!props || !values || !repr)
    throw std::runtime_error("tables VK_KHR_pipeline_executable_properties absentes");
  const VkPipelineInfoKHR info{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, nullptr, pipeline};
  std::uint32_t count = 0;
  check(props(device, &info, &count, nullptr));
  std::vector<VkPipelineExecutablePropertiesKHR> exes(count,
                                                      {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
  check(props(device, &info, &count, exes.data()));
  std::filesystem::create_directories(directory);
  for (std::uint32_t i = 0; i < count; ++i) {
    std::cout << "executable\t" << exes[i].name << "\t" << exes[i].description
              << "\tsubgroup=" << exes[i].subgroupSize << '\n';
    const VkPipelineExecutableInfoKHR ii{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, nullptr, pipeline,
                                         i};
    std::uint32_t n = 0;
    check(values(device, &ii, &n, nullptr));
    std::vector<VkPipelineExecutableStatisticKHR> stats(
        n, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
    check(values(device, &ii, &n, stats.data()));
    for (const auto& s : stats) {
      std::cout << "stat\t" << s.name << "\t";
      switch (s.format) {
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
          std::cout << bool(s.value.b32);
          break;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
          std::cout << s.value.i64;
          break;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
          std::cout << s.value.u64;
          break;
        case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
          std::cout << s.value.f64;
          break;
        default:
          throw std::runtime_error("format statistique inconnu");
      }
      std::cout << '\t' << s.description << '\n';
    }
    check(repr(device, &ii, &n, nullptr));
    std::vector<VkPipelineExecutableInternalRepresentationKHR> reps(
        n, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR});
    check(repr(device, &ii, &n, reps.data()));
    std::vector<std::vector<char>> bytes(n);
    for (std::uint32_t j = 0; j < n; ++j) {
      bytes[j].resize(reps[j].dataSize);
      reps[j].pData = bytes[j].data();
    }
    check(repr(device, &ii, &n, reps.data()));
    std::cout << "representations\t" << n << '\n';
    for (std::uint32_t j = 0; j < n; ++j) {
      const auto filename = std::to_string(i) + "-" + std::to_string(j) + (reps[j].isText ? ".txt" : ".bin");
      auto size = reps[j].dataSize;
      if (size && reps[j].isText && bytes[j][size - 1] == 0) --size;
      std::ofstream out(directory / filename, std::ios::binary);
      out.write(bytes[j].data(), static_cast<std::streamsize>(size));
      if (!out) throw std::runtime_error("écriture de la représentation interne impossible");
      std::cout << "representation\t" << reps[j].name << '\t' << reps[j].description << '\t' << filename
                << '\n';
    }
  }
}
