// What the windows of fused TemporalFix sample of a frame (kernels/spec/tfix_fused.h): the image that the
// network sees and its levels 4 and 2, the colours on ten bits and the features in float16. These images
// stand beside the kept buffer, which has level 8. The encoder and the window are two engines that only share
// this buffer: its images are found by it, made the first time it serves, and gone with it.
#pragma once

#include <cstdint>
#include <expected>
#include <memory>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/destroyed_log.h"
#include "gpu/vulkan/compute/image.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/vulkan.h"

namespace kirari::gpu::vk {

enum class TfixPart : std::uint8_t { Image, Colours4, Traits4, Colours2, Traits2 };

struct TfixFrame {
  BufferView coarse;                       // level 8, by points of kernels::kTfixCoarse halves
  std::shared_ptr<const ImageSet> images;  // one per TfixPart; null when pipelines are rehearsed
  std::uintptr_t key = 0;                  // what the lanes know them by (Recording::writes)

  VkImageView stored(TfixPart part) const;
  VkImageView sampled(TfixPart part) const;
};

class TfixFrames {
 public:
  TfixFrames(VkContext& context, MemoryAllocator& memory)
      : context_(context), memory_(memory), watch_(context.destroyed()) {}
  TfixFrames(const TfixFrames&) = delete;
  TfixFrames& operator=(const TfixFrames&) = delete;

  // The frame of a kept buffer, for a network of height × width; without a buffer, one without images.
  // Refusal: those of ImageSet::create.
  std::expected<TfixFrame, Refusal> of(const BufferView& kept, int height, int width);
  // The same for all the frames: a launch binds the images of several, and names one key.
  std::uintptr_t key() const { return reinterpret_cast<std::uintptr_t>(this); }

 private:
  struct Known {
    BufferView kept;
    int height = 0;
    int width = 0;
    std::shared_ptr<const ImageSet> images;
  };

  VkContext& context_;
  MemoryAllocator& memory_;
  DestroyedWatch watch_;
  std::vector<Known> known_;
};

}  // namespace kirari::gpu::vk
