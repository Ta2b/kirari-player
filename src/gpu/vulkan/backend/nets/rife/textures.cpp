#include "gpu/vulkan/backend/nets/rife/textures.h"

#include <vector>

namespace kirari::gpu::vk {
namespace {

constexpr std::size_t kPerImage = 2;  // its colours, its encoding
constexpr std::size_t kPerTable = 4;  // the flow, and thirteen less four values by four

constexpr std::size_t image_at(unsigned slot) {
  return slot * kPerImage;
}
constexpr std::size_t table_at(int table) {
  return kernels::kFusedImages * kPerImage + static_cast<std::size_t>(table) * kPerTable;
}

}  // namespace

std::expected<RifeTextures, Refusal> RifeTextures::create(VkContext& context, MemoryAllocator& memory,
                                                          int height, int width) {
  const auto h = static_cast<std::uint32_t>(height);
  const auto w = static_cast<std::uint32_t>(width);
  constexpr VkFormat kHalves = VK_FORMAT_R16G16B16A16_SFLOAT;
  std::vector<ImageSpec> specs;
  for (int slot = 0; slot < kernels::kFusedImages; ++slot) {
    specs.push_back({.width = w,
                     .height = h,
                     .sampled = VK_FORMAT_A2B10G10R10_UNORM_PACK32,
                     .stored = VK_FORMAT_R32_UINT});
    specs.push_back({.width = w, .height = h, .sampled = kHalves, .stored = kHalves});
  }
  for (int table = 0; table < kRifeTables; ++table) {
    const std::uint32_t scale = 8U >> static_cast<unsigned>(table);
    const ImageSpec four{.width = w / scale, .height = h / scale, .sampled = kHalves, .stored = kHalves};
    specs.insert(specs.end(), 3, four);
    specs.push_back({.width = w / scale,
                     .height = h / scale,
                     .sampled = VK_FORMAT_R16G16_SFLOAT,
                     .stored = VK_FORMAT_R32_UINT});
  }
  auto set = ImageSet::create(context, memory, specs);
  if (!set) return std::unexpected(set.error());
  return RifeTextures(std::move(*set), height, width);
}

std::array<VkImageView, 2> RifeTextures::stored_image(unsigned slot) const {
  const std::size_t at = image_at(slot);
  return {set_.views(at).stored, set_.views(at + 1).stored};
}

BlockTable RifeTextures::stored_table(const kernels::RifeFusedPlan& plan, int k) const {
  const int reduce = plan.reduce[static_cast<std::size_t>(k)];
  const std::size_t at = table_at(rife_table(reduce));
  return {.key = key(),
          .stored = {set_.views(at).stored, set_.views(at + 1).stored, set_.views(at + 2).stored,
                     set_.views(at + 3).stored},
          .height = height_ / reduce,
          .width = width_ / reduce,
          .add = rife_table_shared(plan, k)};
}

std::array<VkImageView, 4> RifeTextures::images(unsigned first) const {
  const std::size_t a = image_at(first);
  const std::size_t b = image_at(1U - first);
  return {set_.views(a).sampled, set_.views(a + 1).sampled, set_.views(b).sampled, set_.views(b + 1).sampled};
}

std::array<VkImageView, kRifeTables> RifeTextures::flows() const {
  return {set_.views(table_at(0)).sampled, set_.views(table_at(1)).sampled, set_.views(table_at(2)).sampled};
}

std::array<VkImageView, 3> RifeTextures::found(int table) const {
  const std::size_t at = table_at(table);
  return {set_.views(at + 1).sampled, set_.views(at + 2).sampled, set_.views(at + 3).sampled};
}

}  // namespace kirari::gpu::vk
