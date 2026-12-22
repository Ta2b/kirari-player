// RGBA16 UNORM storage images for the tests of the ring writes (the player writes libplacebo's images). The
// image is created with a mutable format: the kernels write it through an R16G16B16A16_UINT view (exact
// unorm16 codes, without the hardware's float conversion), read back through a UNORM view. It stays in
// VK_IMAGE_LAYOUT_GENERAL for its whole life.
#pragma once

#include <cstdint>
#include <expected>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/vulkan.h"

namespace kirari::gpu::vk {

class StorageImage {
 public:
  static constexpr VkFormat kFormat = VK_FORMAT_R16G16B16A16_UNORM;
  static constexpr VkFormat kStorageFormat = VK_FORMAT_R16G16B16A16_UINT;

  // Refusal: InputMismatch (dimensions outside [1, maxImageDimension2D]), FeatureUnavailable (format without
  // storage or sampling), those of the allocator, VulkanCallFailed.
  static std::expected<StorageImage, Refusal> create(VkContext& context, MemoryAllocator& memory,
                                                     std::uint32_t width, std::uint32_t height);

  StorageImage(StorageImage&& other) noexcept;
  StorageImage& operator=(StorageImage&& other) noexcept;
  StorageImage(const StorageImage&) = delete;
  StorageImage& operator=(const StorageImage&) = delete;
  ~StorageImage();

  VkImage image() const { return image_; }
  VkImageView storage_view() const { return storage_view_; }  // R16G16B16A16_UINT, for the kernels
  VkImageView sampled_view() const { return sampled_view_; }  // R16G16B16A16_UNORM, for reading
  std::uint32_t width() const { return width_; }
  std::uint32_t height() const { return height_; }

 private:
  explicit StorageImage(const VkContext* context) : context_(context) {}
  void destroy();

  const VkContext* context_ = nullptr;
  VkImage image_ = VK_NULL_HANDLE;
  Allocation allocation_;
  VkImageView storage_view_ = VK_NULL_HANDLE;
  VkImageView sampled_view_ = VK_NULL_HANDLE;
  std::uint32_t width_ = 0;
  std::uint32_t height_ = 0;
};

// The RGBA16 codes of the image, four per pixel, row by row: host read-back through a staging buffer and an
// awaited submission (tests, tools). The writes must be complete.
std::expected<std::vector<std::uint16_t>, Refusal> read_rgba16(VkContext& context, MemoryAllocator& memory,
                                                               const StorageImage& image);

}  // namespace kirari::gpu::vk
