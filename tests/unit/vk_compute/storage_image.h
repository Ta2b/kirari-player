// RGBA16 UNORM storage images for the tests of the ring writes (the player writes libplacebo's images). The
// image is created with a mutable format: the kernels write it through an R16G16B16A16_UINT view (exact
// unorm16 codes, without the hardware's float conversion), read back through a UNORM view. It stays in
// VK_IMAGE_LAYOUT_GENERAL for its whole life.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <utility>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/image.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/vulkan.h"

namespace kirari::gpu::vk {

class StorageImage {
 public:
  static constexpr VkFormat kFormat = VK_FORMAT_R16G16B16A16_UNORM;
  static constexpr VkFormat kStorageFormat = VK_FORMAT_R16G16B16A16_UINT;

  // Refusal: those of ImageSet::create.
  static std::expected<StorageImage, Refusal> create(VkContext& context, MemoryAllocator& memory,
                                                     std::uint32_t width, std::uint32_t height);

  VkImage image() const { return set_.image(0); }
  VkImageView storage_view() const { return set_.views(0).stored; }   // R16G16B16A16_UINT, for the kernels
  VkImageView sampled_view() const { return set_.views(0).sampled; }  // R16G16B16A16_UNORM, for reading
  std::uint32_t width() const { return width_; }
  std::uint32_t height() const { return height_; }

 private:
  StorageImage(ImageSet set, std::uint32_t width, std::uint32_t height)
      : set_(std::move(set)), width_(width), height_(height) {}

  ImageSet set_;
  std::uint32_t width_ = 0;
  std::uint32_t height_ = 0;
};

// The bytes of a layer of an image in VK_IMAGE_LAYOUT_GENERAL, row by row: host read-back through a staging
// buffer and an awaited submission (tests, tools). The writes must be complete.
std::expected<std::vector<std::byte>, Refusal> read_image(VkContext& context, MemoryAllocator& memory,
                                                          VkImage image, std::uint32_t width,
                                                          std::uint32_t height, std::size_t texel_bytes,
                                                          std::uint32_t layer = 0);
// The RGBA16 codes of the image, four per pixel.
std::expected<std::vector<std::uint16_t>, Refusal> read_rgba16(VkContext& context, MemoryAllocator& memory,
                                                               const StorageImage& image);

}  // namespace kirari::gpu::vk
