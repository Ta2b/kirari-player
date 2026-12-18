// Writing a ring slot (core/ring.h): the slot's VkImage, on the VkDevice shared with render, in
// VK_IMAGE_LAYOUT_GENERAL (kRingLayout), written by ring_store.comp between the wait for the release value
// and the signal of ready_value on the slot's timeline semaphore. One view per slot and per generation; the
// first write of a newer generation removes the views of the old ones, destroyed once their writes have
// completed on the GPU side.
#include <format>

#include "gpu/vulkan/backend/io/kernel_ops.h"
#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kirari_vk_backend_spirv.h"

namespace kirari::gpu::vk {
namespace {

constexpr VkFormat kSlotFormat = VK_FORMAT_R16G16B16A16_UNORM;

std::unexpected<Refusal> refuse_ring(RefusalCode code, std::string text) {
  return std::unexpected(Refusal{.code = code, .detail = std::move(text)});
}

VkImage slot_image(std::uint64_t handle) {
  return detail::to_image(static_cast<std::uintptr_t>(handle));
}

}  // namespace

std::expected<VkImageView, Refusal> VulkanKernelOps::ring_view(const RingSlotDesc& slot) {
  if (slot.generation < ring_generation_) {
    return refuse_ring(RefusalCode::FieldOutOfRange,
                       std::format("ring: generation {} after {}", slot.generation, ring_generation_));
  }
  ring_generation_ = slot.generation;
  for (const RingView& v : ring_views_) {
    if (v.generation == slot.generation && v.index == slot.index && v.image == slot.image) return v.view;
  }
  VkFormatProperties properties{};
  context_.instance_functions().vkGetPhysicalDeviceFormatProperties(context_.physical_device(), kSlotFormat,
                                                                    &properties);
  if ((properties.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) == 0) {
    return refuse_ring(RefusalCode::FeatureUnavailable, "ring: R16G16B16A16_UNORM without storage writes");
  }
  const VkImageViewCreateInfo info{
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = slot_image(slot.image),
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = kSlotFormat,
      .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .levelCount = 1, .layerCount = 1}};
  VkImageView view = VK_NULL_HANDLE;
  if (auto ok = check(context_.fn().vkCreateImageView(context_.device(), &info, nullptr, &view),
                      "vkCreateImageView(ring slot)");
      !ok) {
    return std::unexpected(ok.error());
  }
  ring_views_.push_back(
      {.generation = slot.generation, .index = slot.index, .image = slot.image, .view = view});
  return view;
}

std::expected<VkImageView, Refusal> VulkanKernelOps::ring_slot(const RingSlotDesc& slot,
                                                               const RingWrite& sync, std::uint32_t width,
                                                               std::uint32_t height) {
  if (slot.format != RingFormat::Rgba16Unorm) {
    return refuse_ring(RefusalCode::FormatUnsupported, "ring: Yuv444p16 slot, only Rgba16Unorm is written");
  }
  if (std::cmp_not_equal(slot.width, width) || std::cmp_not_equal(slot.height, height)) {
    return refuse_ring(RefusalCode::ShapeInvalid,
                       std::format("ring: slot {}x{}, frame {}x{}", slot.width, slot.height, width, height));
  }
  if (slot.image == 0 || slot.semaphore == 0) {
    return refuse_ring(
        RefusalCode::FeatureUnavailable,
        "ring: slot without a VkImage or a semaphore of the shared device (import by exported handle not "
        "supported)");
  }
  if (sync.signal_value % 2 != 1 || sync.signal_value <= sync.wait_value) {
    return refuse_ring(RefusalCode::FieldOutOfRange,
                       std::format("ring: signal {} after {}, odd and increasing expected", sync.signal_value,
                                   sync.wait_value));
  }
  return ring_view(slot);
}

std::expected<void, Refusal> VulkanKernelOps::submit_ring(std::string_view stage, Recording& rec,
                                                          VkImageView view, const RingSlotDesc& slot,
                                                          const RingWrite& sync) {
  const VkSemaphore semaphore = detail::to_semaphore(static_cast<std::uintptr_t>(slot.semaphore));
  const std::array<TimelinePoint, 1> wait{TimelinePoint{.semaphore = semaphore, .value = sync.wait_value}};
  const std::array<TimelinePoint, 1> signal{
      TimelinePoint{.semaphore = semaphore, .value = sync.signal_value}};
  const std::span<const TimelinePoint> waits =
      sync.wait_value > 0 ? std::span<const TimelinePoint>(wait) : std::span<const TimelinePoint>();
  if (auto ok = submit(stage, rec, waits, signal); !ok) return ok;
  for (RingView& v : ring_views_) {
    if (v.view == view) v.last_write = queue_.ticket();
  }
  return {};
}

std::expected<void, Refusal> VulkanKernelOps::write_ring(const Tensor& rgb, const RingSlotDesc& slot,
                                                         const RingWrite& sync) {
  auto src = detail::tensor_view(rgb, 3, "ring: RGB tensor");
  if (!src) return std::unexpected(src.error());
  auto view = ring_slot(slot, sync, src->width, src->height);
  if (!view) return std::unexpected(view.error());
  const std::string_view shader = src->precision == Precision::F16 ? "ring_store_f16" : "ring_store";
  const std::array<std::uint32_t, 1> constants{src->precision == Precision::F16 ? 1U : 0U};
  auto pipeline = pipelines_.get({.shader = shader,
                                  .constants = constants,
                                  .buffers = 1,
                                  .images = 1,
                                  .push_bytes = 8,
                                  .spirv = net::spirv::words(shader)});
  if (!pipeline) return std::unexpected(pipeline.error());
  OpKey key;
  key.add(OpCode::WriteRing);
  detail::add_view(key, *src);
  key.add(detail::to_bits(*view));
  auto rec = recording(key, [&](Recorder& r) -> Done {
    const std::array buffers{src->buffer};
    const std::array images{*view};
    const std::array<std::uint32_t, 2> push{src->width, src->height};
    return r.dispatch(**pipeline, buffers, images, std::as_bytes(std::span(push)),
                      {(src->width + 15) / 16, (src->height + 15) / 16, 1});
  });
  if (!rec) return std::unexpected(rec.error());
  return submit_ring("ring write", **rec, *view, slot, sync);
}

std::expected<void, Refusal> VulkanKernelOps::read_ring(const RingSlotDesc& slot, const RingWrite& sync,
                                                        const Tensor& rgb) {
  auto dst = detail::tensor_view(rgb, 3, "ring: RGB tensor read back");
  if (!dst) return std::unexpected(dst.error());
  if (slot.format != RingFormat::Rgba16Unorm)
    return refuse_ring(RefusalCode::FormatUnsupported, "ring: only an Rgba16Unorm slot is read back");
  if (std::cmp_not_equal(slot.width, dst->width) || std::cmp_not_equal(slot.height, dst->height)) {
    return refuse_ring(RefusalCode::ShapeInvalid,
                       std::format("ring: slot {}x{} read back into a {}x{} tensor", slot.width, slot.height,
                                   dst->width, dst->height));
  }
  if (slot.image == 0 || slot.semaphore == 0)
    return refuse_ring(RefusalCode::FeatureUnavailable,
                       "ring: slot read back without a VkImage or a semaphore");
  if (sync.wait_value % 2 != 1 || sync.signal_value != sync.wait_value + 1) {
    return refuse_ring(RefusalCode::FieldOutOfRange,
                       std::format("ring: readback that waits for {} and signals {}, odd then next expected",
                                   sync.wait_value, sync.signal_value));
  }
  auto view = ring_view(slot);
  if (!view) return std::unexpected(view.error());
  const std::string_view shader = dst->precision == Precision::F16 ? "ring_load_f16" : "ring_load";
  const std::array<std::uint32_t, 1> constants{dst->precision == Precision::F16 ? 1U : 0U};
  auto pipeline = pipelines_.get({.shader = shader,
                                  .constants = constants,
                                  .buffers = 1,
                                  .images = 1,
                                  .push_bytes = 8,
                                  .spirv = net::spirv::words(shader)});
  if (!pipeline) return std::unexpected(pipeline.error());
  OpKey key;
  key.add(OpCode::ReadRing);
  detail::add_view(key, *dst);
  key.add(detail::to_bits(*view));
  auto rec = recording(key, [&](Recorder& r) -> Done {
    const std::array buffers{dst->buffer};
    const std::array images{*view};
    const std::array<std::uint32_t, 2> push{dst->width, dst->height};
    return r.dispatch(**pipeline, buffers, images, std::as_bytes(std::span(push)),
                      {(dst->width + 15) / 16, (dst->height + 15) / 16, 1});
  });
  if (!rec) return std::unexpected(rec.error());
  const VkSemaphore semaphore = detail::to_semaphore(static_cast<std::uintptr_t>(slot.semaphore));
  const std::array<TimelinePoint, 1> wait{TimelinePoint{.semaphore = semaphore, .value = sync.wait_value}};
  const std::array<TimelinePoint, 1> signal{
      TimelinePoint{.semaphore = semaphore, .value = sync.signal_value}};
  if (auto ok = submit("ring readback", **rec, wait, signal); !ok) return ok;
  for (RingView& v : ring_views_) {
    if (v.view == *view) v.last_write = queue_.ticket();
  }
  return {};
}

}  // namespace kirari::gpu::vk
