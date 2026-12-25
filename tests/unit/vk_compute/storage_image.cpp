#include "storage_image.h"

#include <array>
#include <cstddef>
#include <cstring>

#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/refuse.h"

namespace kirari::gpu::vk {

std::expected<StorageImage, Refusal> StorageImage::create(VkContext& context, MemoryAllocator& memory,
                                                          std::uint32_t width, std::uint32_t height) {
  const std::array specs{
      ImageSpec{.width = width, .height = height, .sampled = kFormat, .stored = kStorageFormat}};
  auto set = ImageSet::create(context, memory, specs);
  if (!set) return std::unexpected(set.error());
  return StorageImage(std::move(*set), width, height);
}

std::expected<std::vector<std::byte>, Refusal> read_image(VkContext& context, MemoryAllocator& memory,
                                                          VkImage image, std::uint32_t width,
                                                          std::uint32_t height, std::size_t texel_bytes,
                                                          std::uint32_t layer) {
  const std::size_t size = std::size_t{width} * height * texel_bytes;
  auto staging = Buffer::create(context, memory, size, MemoryUse::Readback);
  if (!staging) return std::unexpected(staging.error());
  const DeviceFunctions& fn = context.fn();
  auto copied = context.run_once([&](VkCommandBuffer cb) {  // run_once places the barriers
    const VkBufferImageCopy region{.bufferOffset = 0,
                                   .bufferRowLength = 0,
                                   .bufferImageHeight = 0,
                                   .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                                        .mipLevel = 0,
                                                        .baseArrayLayer = layer,
                                                        .layerCount = 1},
                                   .imageOffset = {.x = 0, .y = 0, .z = 0},
                                   .imageExtent = {.width = width, .height = height, .depth = 1}};
    fn.vkCmdCopyImageToBuffer(cb, image, VK_IMAGE_LAYOUT_GENERAL, staging->handle(), 1, &region);
  });
  if (!copied) return std::unexpected(copied.error());
  std::vector<std::byte> bytes(size);
  std::memcpy(bytes.data(), staging->mapped(), size);
  return bytes;
}

std::expected<std::vector<std::uint16_t>, Refusal> read_rgba16(VkContext& context, MemoryAllocator& memory,
                                                               const StorageImage& image) {
  constexpr std::size_t kTexel = 4 * sizeof(std::uint16_t);
  auto bytes = read_image(context, memory, image.image(), image.width(), image.height(), kTexel);
  if (!bytes) return std::unexpected(bytes.error());
  std::vector<std::uint16_t> codes(bytes->size() / sizeof(std::uint16_t));
  std::memcpy(codes.data(), bytes->data(), bytes->size());
  return codes;
}

}  // namespace kirari::gpu::vk
