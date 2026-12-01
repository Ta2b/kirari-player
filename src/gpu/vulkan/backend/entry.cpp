// Points d'entrée de kirari_backend_vulkan (gpu/backend.h), seuls symboles exportés de la
// bibliothèque (entry_points.h).
#include "gpu/vulkan/backend/entry_points.h"

#if defined(KIRARI_VULKAN_SHARED_MODELS)
#include "gpu/vulkan/backend/shared_models/shared_models.h"
#endif

namespace {

kirari::gpu::vk::BackendOptions vulkan_options() {
#if defined(KIRARI_VULKAN_SHARED_MODELS)
  return {.shared_models = kirari::gpu::vk::make_shared_model_provider};
#else
  return {};
#endif
}

}  // namespace

KIRARI_VULKAN_BACKEND_ENTRY_POINTS("Vulkan", vulkan_options)
