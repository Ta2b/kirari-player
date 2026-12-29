#include "gpu/vulkan/compute/image.h"

#include <algorithm>
#include <array>
#include <format>
#include <string_view>
#include <utility>

#include "gpu/vulkan/compute/refuse.h"

namespace kirari::gpu::vk {
namespace {

constexpr VkImageSubresourceRange color_layers(std::uint32_t first, std::uint32_t count) {
  return {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
          .baseMipLevel = 0,
          .levelCount = 1,
          .baseArrayLayer = first,
          .layerCount = count};
}

Done check_format(const VkContext& context, VkFormat format, VkFormatFeatureFlags needed,
                  std::string_view what) {
  VkFormatProperties properties{};
  context.instance_functions().vkGetPhysicalDeviceFormatProperties(context.physical_device(), format,
                                                                   &properties);
  if ((properties.optimalTilingFeatures & needed) != needed)
    return refuse(RefusalCode::FeatureUnavailable,
                  std::format("{}: images of format {} cannot be {}", context.caps().device_name,
                              static_cast<int>(format), what));
  return {};
}

Done check_spec(const VkContext& context, const ImageSpec& spec) {
  const std::uint32_t limit = context.caps().max_image_dimension_2d;
  if (spec.width == 0 || spec.height == 0 || spec.width > limit || spec.height > limit)
    return refuse(RefusalCode::InputMismatch,
                  std::format("image {}x{} outside [1, {}]", spec.width, spec.height, limit));
  if (spec.layers == 0 || spec.layers > ImageSet::kMostLayers)
    return refuse(RefusalCode::InputMismatch, std::format("image of {} layers", spec.layers));
  if (auto ok = check_format(context, spec.stored, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT, "written"); !ok)
    return ok;
  return check_format(context, spec.sampled,
                      VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT,
                      "filtered");
}

// Whether the device writes and filters an image of this spec row after row.
bool takes_rows(const VkContext& context, const ImageSpec& spec) {
  const InstanceFunctions& fn = context.instance_functions();
  const auto offered = [&](VkFormat format, VkFormatFeatureFlags needed, VkImageUsageFlags usage) {
    VkFormatProperties properties{};
    fn.vkGetPhysicalDeviceFormatProperties(context.physical_device(), format, &properties);
    if ((properties.linearTilingFeatures & needed) != needed) return false;
    VkImageFormatProperties most{};
    return fn.vkGetPhysicalDeviceImageFormatProperties(context.physical_device(), format, VK_IMAGE_TYPE_2D,
                                                       VK_IMAGE_TILING_LINEAR, usage, 0,
                                                       &most) == VK_SUCCESS &&
           spec.width <= most.maxExtent.width && spec.height <= most.maxExtent.height;
  };
  return spec.in_rows && spec.layers == 1 &&
         offered(spec.stored, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT,
                 VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
         offered(spec.sampled,
                 VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
}

std::expected<VkImage, Refusal> make_image(const VkContext& context, const ImageSpec& spec, Tiling tiling) {
  // The usage that one of the two formats alone has goes to its view (EXTENDED_USAGE).
  const std::array formats{spec.sampled, spec.stored};
  const VkImageFormatListCreateInfo list{.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
                                         .viewFormatCount = static_cast<std::uint32_t>(formats.size()),
                                         .pViewFormats = formats.data()};
  const bool cast = spec.sampled != spec.stored;
  const VkImageCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .pNext = cast ? &list : nullptr,
      .flags =
          cast ? VkImageCreateFlags{VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT}
               : VkImageCreateFlags{0},
      .imageType = VK_IMAGE_TYPE_2D,
      .format = spec.sampled,
      .extent = {.width = spec.width, .height = spec.height, .depth = 1},
      .mipLevels = 1,
      .arrayLayers = spec.layers,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = tiling == Tiling::Linear ? VK_IMAGE_TILING_LINEAR : VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
  VkImage image = VK_NULL_HANDLE;
  if (auto ok = check(context.fn().vkCreateImage(context.device(), &info, nullptr, &image), "vkCreateImage");
      !ok)
    return std::unexpected(ok.error());
  return image;
}

std::expected<VkImageView, Refusal> make_view(const VkContext& context, VkImage image, VkFormat format,
                                              VkImageUsageFlags usage,
                                              const VkImageSubresourceRange& layers) {
  const VkImageViewUsageCreateInfo restricted{.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
                                              .usage = usage};
  const VkImageViewCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .pNext = &restricted,
      .image = image,
      .viewType = layers.layerCount > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = layers};
  VkImageView view = VK_NULL_HANDLE;
  if (auto ok =
          check(context.fn().vkCreateImageView(context.device(), &info, nullptr, &view), "vkCreateImageView");
      !ok)
    return std::unexpected(ok.error());
  return view;
}

}  // namespace

std::expected<ImageSet, Refusal> ImageSet::create(VkContext& context, MemoryAllocator& memory,
                                                  std::span<const ImageSpec> specs) {
  if (specs.empty()) return refuse(RefusalCode::InputMismatch, "no image to make");
  ImageSet set(&context);
  set.images_.reserve(specs.size());
  for (const ImageSpec& spec : specs) {
    if (auto ok = check_spec(context, spec); !ok) return std::unexpected(ok.error());
    const Tiling tiling = takes_rows(context, spec) ? Tiling::Linear : Tiling::Optimal;
    auto image = make_image(context, spec, tiling);
    if (!image) return std::unexpected(image.error());
    set.images_.push_back({.image = *image, .views = {}, .others = {}, .tiling = tiling});
  }
  for (const Tiling tiling : {Tiling::Linear, Tiling::Optimal})
    if (auto ok = set.bind_memory(memory, tiling); !ok) return std::unexpected(ok.error());
  for (std::size_t i = 0; i < specs.size(); ++i) {
    Made& made = set.images_[i];
    auto stored = make_view(context, made.image, specs[i].stored, VK_IMAGE_USAGE_STORAGE_BIT,
                            color_layers(0, specs[i].layers));
    if (!stored) return std::unexpected(stored.error());
    made.views.stored = *stored;
    made.others.reserve(specs[i].layers - 1);
    for (std::uint32_t layer = 0; layer < specs[i].layers; ++layer) {
      auto sampled = make_view(context, made.image, specs[i].sampled, VK_IMAGE_USAGE_SAMPLED_BIT,
                               color_layers(layer, 1));
      if (!sampled) return std::unexpected(sampled.error());
      if (layer == 0)
        made.views.sampled = *sampled;
      else
        made.others.push_back(*sampled);
    }
  }
  std::vector<VkImageMemoryBarrier> barriers;
  barriers.reserve(set.images_.size());
  for (const Made& made : set.images_)
    barriers.push_back({.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                        .dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                        .image = made.image,
                        .subresourceRange = color_layers(0, VK_REMAINING_ARRAY_LAYERS)});
  auto ready = context.run_once([&](VkCommandBuffer cb) {
    context.fn().vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                      VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr,
                                      static_cast<std::uint32_t>(barriers.size()), barriers.data());
  });
  if (!ready) return std::unexpected(ready.error());
  return set;
}

// One portion for all the images of a tiling: their requirements name the same memory types, as the
// specification has it for images of one tiling.
Done ImageSet::bind_memory(MemoryAllocator& memory, Tiling tiling) {
  const DeviceFunctions& fn = context_->fn();
  VkMemoryRequirements all{.size = 0, .alignment = 1, .memoryTypeBits = ~0U};
  std::vector<VkDeviceSize> offsets;
  offsets.reserve(images_.size());
  for (const Made& made : images_) {
    if (made.tiling != tiling) continue;
    VkMemoryRequirements one{};
    fn.vkGetImageMemoryRequirements(context_->device(), made.image, &one);
    offsets.push_back((all.size + one.alignment - 1) / one.alignment * one.alignment);
    all.size = offsets.back() + one.size;
    all.alignment = std::max(all.alignment, one.alignment);
    all.memoryTypeBits &= one.memoryTypeBits;
  }
  if (offsets.empty()) return {};
  auto allocation = memory.allocate(all, MemoryUse::Device, tiling);
  if (!allocation) return std::unexpected(allocation.error());
  Allocation& taken = allocations_[static_cast<std::size_t>(tiling)];
  taken = std::move(*allocation);
  auto offset = offsets.begin();
  for (const Made& made : images_) {
    if (made.tiling != tiling) continue;
    if (auto ok = check(
            fn.vkBindImageMemory(context_->device(), made.image, taken.memory(), taken.offset() + *offset++),
            "vkBindImageMemory");
        !ok)
      return ok;
  }
  return {};
}

ImageSet::ImageSet(ImageSet&& other) noexcept
    : context_(other.context_),
      allocations_(std::move(other.allocations_)),
      images_(std::exchange(other.images_, {})) {}

ImageSet& ImageSet::operator=(ImageSet&& other) noexcept {
  if (this != &other) {
    destroy();
    context_ = other.context_;
    allocations_ = std::move(other.allocations_);
    images_ = std::exchange(other.images_, {});
  }
  return *this;
}

ImageSet::~ImageSet() {
  destroy();
}

void ImageSet::destroy() {
  if (!images_.empty() && !context_->stalled()) {  // a stuck GPU keeps the images and their views
    const DeviceFunctions& fn = context_->fn();
    const VkDevice device = context_->device();
    for (const Made& made : images_) {
      if (made.views.stored != VK_NULL_HANDLE) fn.vkDestroyImageView(device, made.views.stored, nullptr);
      if (made.views.sampled != VK_NULL_HANDLE) fn.vkDestroyImageView(device, made.views.sampled, nullptr);
      for (const VkImageView view : made.others) fn.vkDestroyImageView(device, view, nullptr);
      fn.vkDestroyImage(device, made.image, nullptr);
      context_->destroyed().note(handle_word(made.image));
    }
  }
  images_.clear();
  allocations_ = {};
}

}  // namespace kirari::gpu::vk
