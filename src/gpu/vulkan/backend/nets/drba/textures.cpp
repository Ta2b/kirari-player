#include "gpu/vulkan/backend/nets/drba/textures.h"

#include <vector>

namespace kirari::gpu::vk {
namespace {

constexpr std::size_t kSizes = 2;                          // an eighth, a quarter
constexpr std::size_t kPerSize = 1 + kDrbaEncodingTexels;  // the colours, the encoding
constexpr std::size_t kPerTable = 4;                       // the flow, and thirteen less four values by four
constexpr int kTables = 2;                                 // of blocks 0 and 1

constexpr std::size_t image_at(unsigned slot, std::size_t size) {
  return (slot * kSizes + size) * kPerSize;
}
constexpr std::size_t table_at(int k) {
  return kernels::kDrbaFusedImages * kSizes * kPerSize + static_cast<std::size_t>(k) * kPerTable;
}

}  // namespace

std::expected<DrbaTextures, Refusal> DrbaTextures::create(VkContext& context, MemoryAllocator& memory,
                                                          int height, int width) {
  const auto of = [&](int reduce, VkFormat sampled, VkFormat stored) {
    return ImageSpec{.width = static_cast<std::uint32_t>(width / reduce),
                     .height = static_cast<std::uint32_t>(height / reduce),
                     .sampled = sampled,
                     .stored = stored};
  };
  constexpr VkFormat kHalves = VK_FORMAT_R16G16B16A16_SFLOAT;
  std::vector<ImageSpec> specs;
  for (int slot = 0; slot < kernels::kDrbaFusedImages; ++slot) {
    for (const int k : {1, 2}) {
      const int reduce = kernels::drba_fused_reduce(k);
      specs.push_back(of(reduce, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_R32_UINT));
      specs.insert(specs.end(), kDrbaEncodingTexels, of(reduce, kHalves, kHalves));
    }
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

std::array<VkImageView, 2> DrbaTextures::stored_colors(unsigned slot) const {
  return {set_.views(image_at(slot, 0)).stored, set_.views(image_at(slot, 1)).stored};
}

std::array<VkImageView, 2 * kDrbaEncodingTexels> DrbaTextures::stored_encoding(unsigned slot) const {
  std::array<VkImageView, 2 * kDrbaEncodingTexels> views{};
  for (std::size_t i = 0; i < views.size(); ++i) {
    const std::size_t size = i / kDrbaEncodingTexels;
    views[i] = set_.views(image_at(slot, size) + 1 + i % kDrbaEncodingTexels).stored;
  }
  return views;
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
  for (std::size_t i = 0; i < views.size(); ++i) {
    const auto image = static_cast<unsigned>(i / kPerSize);
    const std::size_t at = image_at((first + image) % kernels::kDrbaFusedImages, k == 1 ? 0 : 1);
    views[i] = set_.views(at + i % kPerSize).sampled;
  }
  return views;
}

std::array<VkImageView, 4> DrbaTextures::found(int k) const {
  const std::size_t at = table_at(k);
  return {set_.views(at).sampled, set_.views(at + 1).sampled, set_.views(at + 2).sampled,
          set_.views(at + 3).sampled};
}

}  // namespace kirari::gpu::vk
