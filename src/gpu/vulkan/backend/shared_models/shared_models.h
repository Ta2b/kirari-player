#pragma once

#include "gpu/vulkan/backend/shared_model_runtime.h"

namespace kirari::gpu::vk {

std::expected<std::unique_ptr<SharedModelProvider>, Refusal> make_shared_model_provider(
    const BackendInit& init, VkContext& context, MemoryAllocator& memory, PipelineCache& pipelines);

}  // namespace kirari::gpu::vk
