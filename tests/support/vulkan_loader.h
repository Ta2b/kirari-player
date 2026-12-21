// The Vulkan loader's vkGetInstanceProcAddr for the tests that create a libplacebo instance, given to
// pl_vk_inst_create as the player does (placebo_open.cpp): the vcpkg port of libplacebo, on Windows, is built
// without a link to the loader (-Dvk-proc-addr=disabled), and without it the instance fails, so every such
// test was skipped, even on a PC with a GPU. Elsewhere, nullptr: libplacebo takes the loader it is linked
// against.
#pragma once

#include <type_traits>

#include <libplacebo/vulkan.h>

#include "core/dynamic_library.h"

namespace kirari::test {

inline PFN_vkGetInstanceProcAddr vulkan_loader() {
#if defined(_WIN32)
  static const auto library = kirari::DynamicLibrary::open_system("vulkan-1.dll");
  if (!library) return nullptr;
  const auto entry =
      library->symbol<std::remove_pointer_t<PFN_vkGetInstanceProcAddr>>("vkGetInstanceProcAddr");
  return entry ? *entry : nullptr;
#else
  return nullptr;
#endif
}

}  // namespace kirari::test
