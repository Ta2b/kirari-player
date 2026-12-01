#pragma once

#include "core/gpu_device.h"
#include "gpu/vulkan/compute/context.h"

namespace kirari::bake::detail {

gpu::vk::AdoptedDevice borrowed_compute(const GpuDevice& device);

}  // namespace kirari::bake::detail
