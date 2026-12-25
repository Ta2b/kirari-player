#include "gpu/vulkan/backend/nets/tfix/frames.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <utility>

#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::vk {
namespace {

std::array<ImageSpec, 5> specs_of(int height, int width) {
  const auto image = [](const kernels::TfixDims& size, VkFormat sampled, VkFormat stored) {
    return ImageSpec{.width = static_cast<std::uint32_t>(size.width),
                     .height = static_cast<std::uint32_t>(size.height),
                     .sampled = sampled,
                     .stored = stored};
  };
  const auto colours = [&](const kernels::TfixDims& size) {
    return image(size, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_R32_UINT);
  };
  const auto traits = [&](const kernels::TfixDims& size) {
    return image(size, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT);
  };
  const kernels::TfixDims four = kernels::tfix_level(1, height, width);
  const kernels::TfixDims two = kernels::tfix_level(2, height, width);
  return {colours({.channels = kernels::kTfixImage, .height = height, .width = width}), colours(four),
          traits(four), colours(two), traits(two)};
}

}  // namespace

VkImageView TfixFrame::stored(TfixPart part) const {
  return images == nullptr ? VK_NULL_HANDLE : images->views(static_cast<std::size_t>(part)).stored;
}

VkImageView TfixFrame::sampled(TfixPart part) const {
  return images == nullptr ? VK_NULL_HANDLE : images->views(static_cast<std::size_t>(part)).sampled;
}

std::expected<TfixFrame, Refusal> TfixFrames::of(const BufferView& kept, int height, int width) {
  if (kept.buffer == VK_NULL_HANDLE) return TfixFrame{.coarse = kept, .images = nullptr, .key = key()};
  // The recordings that still read the images of a buffer that is gone hold them (Recorder::hold).
  if (watch_.advance()) std::erase_if(known_, [&](const Known& one) { return watch_.gone(one.kept.buffer); });
  auto found = std::ranges::find(known_, kept, &Known::kept);
  if (found == known_.end() || found->height != height || found->width != width) {
    const auto specs = specs_of(height, width);
    auto made = ImageSet::create(context_, memory_, specs);
    if (!made) return std::unexpected(std::move(made.error()));
    if (found == known_.end()) found = known_.emplace(known_.end());
    *found = {.kept = kept,
              .height = height,
              .width = width,
              .images = std::make_shared<const ImageSet>(std::move(*made))};
  }
  return TfixFrame{.coarse = kept, .images = found->images, .key = key()};
}

}  // namespace kirari::gpu::vk
