// Descriptor sets of a recording: one per dispatch, drawn from pools with the bounds of its creation. A full
// pool opens another, large enough for the requested set: the size of a recording (a downscaled ingest and
// its views) does not make it fail. Beyond kMaxPools pools, the request is refused (GpuMemoryExhausted)
// before reaching the driver; nothing is ever rewritten after recording, which can be replayed as is.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/refuse.h"
#include "gpu/vulkan/compute/vulkan.h"

namespace kirari::gpu::vk {

struct DescriptorLimits {
  std::uint32_t sets = 64;      // dispatches per recording
  std::uint32_t buffers = 512;  // storage buffers, all sets together
  std::uint32_t images = 16;    // images, storage or sampled
};

class DescriptorArena {
 public:
  static constexpr std::size_t kMaxPools = 16;

  // Refusal: FieldOutOfRange (zero bound), VulkanCallFailed.
  static std::expected<DescriptorArena, Refusal> create(const VkContext& context, DescriptorLimits limits);

  DescriptorArena(DescriptorArena&& other) noexcept;
  DescriptorArena& operator=(DescriptorArena&& other) noexcept;
  DescriptorArena(const DescriptorArena&) = delete;
  DescriptorArena& operator=(const DescriptorArena&) = delete;
  ~DescriptorArena();

  // A set for this pipeline, its buffers at bindings 0..n−1 then its images (views in
  // VK_IMAGE_LAYOUT_GENERAL): the storage ones (pipeline.images()), then the sampled ones
  // (pipeline.sampled(), with the pipeline's immutable sampler). Refusal: GpuMemoryExhausted (kMaxPools pools
  // full), VulkanCallFailed.
  std::expected<VkDescriptorSet, Refusal> bind(const Pipeline& pipeline, std::span<const BufferView> buffers,
                                               std::span<const VkImageView> images);

  std::uint32_t sets_used() const { return total_sets_; }
  std::size_t pools() const { return pools_.size(); }

 private:
  DescriptorArena(const VkContext* context, DescriptorLimits limits) : context_(context), limits_(limits) {}
  // A new pool, with the arena's bounds and at least those of a set of buffers buffers and images images; it
  // becomes the current one.
  Done open_pool(std::uint32_t buffers, std::uint32_t images);
  void destroy();

  const VkContext* context_ = nullptr;
  std::vector<VkDescriptorPool> pools_;
  DescriptorLimits limits_;
  DescriptorLimits current_;  // the bounds of the current pool, the last one
  std::uint32_t sets_ = 0;    // drawn from the current pool
  std::uint32_t buffers_ = 0;
  std::uint32_t images_ = 0;
  std::uint32_t total_sets_ = 0;
};

}  // namespace kirari::gpu::vk
