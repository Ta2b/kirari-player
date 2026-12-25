#include "gpu/vulkan/backend/nets/drba/textures.h"

#include <vector>

namespace kirari::gpu::vk {
namespace {

constexpr std::size_t kSizes = 2;                        // an eighth, a quarter
constexpr std::size_t kPerSize = 2;                      // the colours, the encoding
constexpr std::size_t kPerSlot = kSizes * kPerSize + 1;  // then the colours at a sixteenth
constexpr std::size_t kPerTable = 4;                     // the flow, and thirteen less four values by four
constexpr int kTables = 2;                               // of blocks 0 and 1

constexpr std::size_t image_at(unsigned slot, std::size_t size) {
  return slot * kPerSlot + size * kPerSize;
}
constexpr std::size_t table_at(int k) {
  return kernels::kDrbaFusedImages * kPerSlot + static_cast<std::size_t>(k) * kPerTable;
}

}  // namespace

std::expected<DrbaTextures, Refusal> DrbaTextures::create(VkContext& context, MemoryAllocator& memory,
                                                          int height, int width) {
  const auto of = [&](int reduce, VkFormat sampled, VkFormat stored, std::size_t layers = 1) {
    return ImageSpec{.width = static_cast<std::uint32_t>(width / reduce),
                     .height = static_cast<std::uint32_t>(height / reduce),
                     .sampled = sampled,
                     .stored = stored,
                     .layers = static_cast<std::uint32_t>(layers)};
  };
  constexpr VkFormat kHalves = VK_FORMAT_R16G16B16A16_SFLOAT;
  std::vector<ImageSpec> specs;
  const auto colors = [&](int k) {
    return of(kernels::drba_fused_reduce(k), VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_R32_UINT);
  };
  for (int slot = 0; slot < kernels::kDrbaFusedImages; ++slot) {
    for (const int k : {1, 2}) {
      specs.push_back(colors(k));
      specs.push_back(of(kernels::drba_fused_reduce(k), kHalves, kHalves, kDrbaEncodingTexels));
    }
    specs.push_back(colors(0));
  }
  for (int k = 0; k < kTables; ++k) {
    const int reduce = kernels::drba_fused_reduce(k);
    specs.insert(specs.end(), kPerTable - 1, of(reduce, kHalves, kHalves));
    specs.push_back(of(reduce, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R32_UINT));
  }
  auto set = ImageSet::create(context, memory, specs);
  if (!set) return std::unexpected(set.error());
  return DrbaTextures(std::move(*set), height, width);
}

std::array<VkImageView, kernels::kDrbaFusedBlocks> DrbaTextures::stored_colors(unsigned slot) const {
  return {set_.views(image_at(slot, 0)).stored, set_.views(image_at(slot, 1)).stored,
          set_.views(image_at(slot, kSizes)).stored};
}

VkImage DrbaTextures::encoding(unsigned slot, bool eighth) const {
  return set_.image(image_at(slot, eighth ? 0 : 1) + 1);
}

std::array<VkImageView, 2> DrbaTextures::stored_encoding(unsigned slot) const {
  return {set_.views(image_at(slot, 1) + 1).stored, set_.views(image_at(slot, 0) + 1).stored};
}

BlockTable DrbaTextures::stored_table(int k) const {
  const std::size_t at = table_at(k);
  const int reduce = kernels::drba_fused_reduce(k);
  return {.key = key(),
          .stored = {set_.views(at).stored, set_.views(at + 1).stored, set_.views(at + 2).stored,
                     set_.views(at + 3).stored},
          .height = height_ / reduce,
          .width = width_ / reduce};
}

std::array<VkImageView, kernels::kDrbaFusedImages * (1 + kDrbaEncodingTexels)> DrbaTextures::images(
    int k, unsigned first) const {
  std::array<VkImageView, kernels::kDrbaFusedImages * (1 + kDrbaEncodingTexels)> views{};
  const std::size_t encoded = k == 1 ? 0 : 1;
  for (std::size_t i = 0; VkImageView& view : views) {
    const auto slot =
        (first + static_cast<unsigned>(i / (1 + kDrbaEncodingTexels))) % kernels::kDrbaFusedImages;
    const std::size_t texel = i++ % (1 + kDrbaEncodingTexels);
    view = texel == 0 ? set_.views(image_at(slot, k == 0 ? kSizes : encoded)).sampled
                      : set_.sampled_layer(image_at(slot, encoded) + 1, texel - 1);
  }
  return views;
}

std::array<VkImageView, 4> DrbaTextures::found(int k) const {
  const std::size_t at = table_at(k);
  return {set_.views(at).sampled, set_.views(at + 1).sampled, set_.views(at + 2).sampled,
          set_.views(at + 3).sampled};
}

}  // namespace kirari::gpu::vk
