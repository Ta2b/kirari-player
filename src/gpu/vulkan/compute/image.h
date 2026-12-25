// Images that the kernels write texel by texel and sample through the texture units, made together: one
// portion of memory for all, and one transition to VK_IMAGE_LAYOUT_GENERAL, where they stay. Each has a view
// for the writes and one for the samples, in formats of their own: every device writes R32_UINT, few write
// the ten-bit colours that all of them filter. Like a buffer, the set must outlive any recording that binds
// it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/vulkan.h"

namespace kirari::gpu::vk {

struct ImageSpec {
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  VkFormat sampled = VK_FORMAT_UNDEFINED;
  VkFormat stored = VK_FORMAT_UNDEFINED;  // as many bytes per texel
};

struct ImageViews {
  VkImageView stored = VK_NULL_HANDLE;
  VkImageView sampled = VK_NULL_HANDLE;
};

class ImageSet {
 public:
  // An image per spec, in this order; their content is undefined until a kernel writes it. Refusal:
  // InputMismatch (no image, or a side outside [1, maxImageDimension2D]), FeatureUnavailable (a format that
  // the device does not write, or does not filter), those of the allocator, VulkanCallFailed.
  static std::expected<ImageSet, Refusal> create(VkContext& context, MemoryAllocator& memory,
                                                 std::span<const ImageSpec> specs);

  ImageSet(ImageSet&& other) noexcept;
  ImageSet& operator=(ImageSet&& other) noexcept;
  ImageSet(const ImageSet&) = delete;
  ImageSet& operator=(const ImageSet&) = delete;
  ~ImageSet();

  std::size_t size() const { return images_.size(); }
  VkImage image(std::size_t i) const { return images_[i].image; }
  const ImageViews& views(std::size_t i) const { return images_[i].views; }
  // What the lanes know the set by (Recording::writes): what binds its images waits for what binds them, not
  // for what binds any image.
  std::uintptr_t key() const { return static_cast<std::uintptr_t>(handle_word(images_.front().image)); }

 private:
  struct Made {
    VkImage image = VK_NULL_HANDLE;
    ImageViews views;
  };

  explicit ImageSet(const VkContext* context) : context_(context) {}
  Done bind_memory(MemoryAllocator& memory);
  void destroy();

  const VkContext* context_ = nullptr;
  Allocation allocation_;
  std::vector<Made> images_;
};

}  // namespace kirari::gpu::vk
