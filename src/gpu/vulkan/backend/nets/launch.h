// A launch of one of the backend's own kernels (../shaders, kirari_vk_backend_spirv.h) in a recording: what
// the fused engines do for each of theirs.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/refuse.h"

namespace kirari::gpu::vk {

struct Launch {
  std::string_view shader;
  std::span<const std::uint32_t> constants;
  std::span<const BufferView> buffers;
  detail::Textures images;
  std::span<const std::byte> push;
  std::array<std::uint32_t, 3> groups{1, 1, 1};
  std::uint32_t subgroup_size = 0;  // PipelineDesc::subgroup_size
  DispatchOrder order = DispatchOrder::AfterPrevious;
};

// While the pipelines are rehearsed (PipelineCache::rehearse), only takes note of its own. Refusal: those of
// PipelineCache::get and of Recorder::dispatch.
Done record_launch(PipelineCache& pipelines, Recorder& recorder, const Launch& launch);

}  // namespace kirari::gpu::vk
