// The slot of the ring (core/ring.h) as an R16G16B16A16_UNORM view in VK_IMAGE_LAYOUT_GENERAL: written from
// an RGB tensor, read back into one. The semaphores and the views are the backend's (backend/io/ring.cpp).
#include <array>

#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/kernel_runner.h"

namespace kirari::gpu::vk {

using detail::bytes_of;
using detail::groups_for;

Done KernelRunner::ring_store(Recorder& recorder, const TensorView& rgb, VkImageView slot) {
  if (auto ok = check_tensor(rgb, 3, context_->caps().enabled, "ring: RGB tensor"); !ok) return ok;
  const std::array buffers{rgb.buffer};
  const std::array images{slot};
  const std::array<std::uint32_t, 2> push{rgb.width, rgb.height};
  return detail::run(*pipelines_, recorder, "ring_store", rgb.precision, {}, buffers, images, bytes_of(push),
                     {groups_for(rgb.width), groups_for(rgb.height), 1});
}

Done KernelRunner::ring_load(Recorder& recorder, VkImageView slot, const TensorView& rgb) {
  if (auto ok = check_tensor(rgb, 3, context_->caps().enabled, "ring: RGB tensor"); !ok) return ok;
  const std::array constants{detail::by_fours(rgb) ? 1U : 0U};
  const std::array buffers{rgb.buffer};
  const std::array images{slot};
  const std::array<std::uint32_t, 2> push{rgb.width, rgb.height};
  return detail::run(*pipelines_, recorder, "ring_load", rgb.precision, constants, buffers, images,
                     bytes_of(push), {groups_for(rgb.width, 32), groups_for(rgb.height), 1});
}

}  // namespace kirari::gpu::vk
