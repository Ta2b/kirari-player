// Vulkan loader opened at run time: libvulkan.so.1, vulkan-1.dll or libvulkan.1.dylib. The player never links
// to Vulkan; the normal case receives libplacebo's vkGetInstanceProcAddr, and this library only serves the
// tests, the tools and the bench.
#pragma once

#include <expected>
#include <filesystem>
#include <utility>

#include "core/dynamic_library.h"
#include "core/types.h"
#include "gpu/vulkan/compute/vulkan.h"

namespace kirari::gpu::vk {

class VulkanLibrary {
 public:
  // The system loader, looked up by the dynamic loader under its usual name.
  static std::expected<VulkanLibrary, Refusal> open_system();
  // A specific loader: tests (dummy path), tools. Refusal LibraryUnavailable if the library does not open or
  // does not export vkGetInstanceProcAddr.
  static std::expected<VulkanLibrary, Refusal> open(const std::filesystem::path& path);

  // Valid as long as the library lives.
  PFN_vkGetInstanceProcAddr get_instance_proc_addr() const { return get_instance_proc_addr_; }

 private:
  VulkanLibrary(DynamicLibrary library, PFN_vkGetInstanceProcAddr entry)
      : library_(std::move(library)), get_instance_proc_addr_(entry) {}
  static std::expected<VulkanLibrary, Refusal> wrap(DynamicLibrary library);

  // Opening, moving and closing are those of core: a fix to one (error text, search folders) holds for the
  // other.
  DynamicLibrary library_;
  PFN_vkGetInstanceProcAddr get_instance_proc_addr_ = nullptr;
};

}  // namespace kirari::gpu::vk
