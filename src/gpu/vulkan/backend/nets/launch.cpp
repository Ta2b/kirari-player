#include "gpu/vulkan/backend/nets/launch.h"

#include <expected>
#include <vector>

#include "kirari_vk_backend_spirv.h"

namespace kirari::gpu::vk {

Done record_launch(PipelineCache& pipelines, Recorder& recorder, const Launch& launch) {
  const detail::Textures& images = launch.images;
  const PipelineDesc desc{.shader = launch.shader,
                          .constants = launch.constants,
                          .buffers = static_cast<std::uint32_t>(launch.buffers.size()),
                          .images = static_cast<std::uint32_t>(images.stored.size()),
                          .sampled = static_cast<std::uint32_t>(images.sampled.size()),
                          .linear = !images.sampled.empty(),
                          .zeros_outside = images.zeros_outside,
                          .push_bytes = static_cast<std::uint32_t>(launch.push.size()),
                          .spirv = net::spirv::words(launch.shader),
                          .subgroup_size = launch.subgroup_size};
  if (pipelines.rehearses(desc)) return {};
  auto pipeline = pipelines.get(desc);
  if (!pipeline) return std::unexpected(pipeline.error());
  std::vector<VkImageView> views(images.stored.begin(), images.stored.end());
  views.insert(views.end(), images.sampled.begin(), images.sampled.end());
  return recorder.dispatch(**pipeline, launch.buffers, views, launch.push, launch.groups, launch.order,
                           images.key);
}

}  // namespace kirari::gpu::vk
