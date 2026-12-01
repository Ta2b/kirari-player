// Points d'entrée de kirari_backend_vulkan (gpu/backend.h), seuls symboles exportés de la
// bibliothèque (entry_points.h).
#include "gpu/vulkan/backend/entry_points.h"
#include <cstdlib>
#include <string_view>

namespace {

kirari::gpu::vk::BackendOptions vulkan_options() {
  const char* opt=std::getenv("KIRARI_AB_RIFE_VK_GRID_MOTION_B2_PRIVATE");  // env: banc privé
  kirari::gpu::vk::BackendOptions options;
  options.rife_fused_for_tests=opt!=nullptr && std::string_view(opt)=="1";
  return options;
}

}  // namespace

KIRARI_VULKAN_BACKEND_ENTRY_POINTS("Vulkan", vulkan_options)
