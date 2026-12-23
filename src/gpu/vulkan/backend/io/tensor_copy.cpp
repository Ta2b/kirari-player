// Host copies of a dense tensor (KernelOps::write_tensor, read_tensor), for the native kernel verdict
// (app/play/engines/verdict_probes.h): outside playback, each copy waits for the end of everything the lanes
// have received.
#include <cstring>
#include <format>
#include <span>

#include "gpu/vulkan/backend/io/kernel_ops.h"
#include "gpu/vulkan/backend/io/kernel_ops_detail.h"
#include "gpu/vulkan/compute/buffer.h"

namespace kirari::gpu::vk {
namespace {

std::expected<void, Refusal> dense(const Tensor& tensor, std::size_t bytes) {
  if (tensor.handle == 0 || dense_tensor_bytes(tensor.type, tensor.shape) != bytes)
    return refuse(RefusalCode::ShapeInvalid, "host copy: different tensor size");
  return {};
}

}  // namespace

std::expected<void, Refusal> VulkanKernelOps::settle_lanes() {
  if (auto ok = queue_.flush(); !ok) return ok;
  for (const TimelinePoint& point : queue_.lasts())
    if (auto ok = context_.wait_on_host(point); !ok) return ok;
  return {};
}

std::expected<void, Refusal> VulkanKernelOps::copy_now(VkBuffer from, VkDeviceSize from_offset, VkBuffer to,
                                                       VkDeviceSize to_offset, VkDeviceSize size) {
  if (auto ok = settle_lanes(); !ok) return ok;
  return context_.run_once([&](VkCommandBuffer cb) {
    const VkBufferCopy region{.srcOffset = from_offset, .dstOffset = to_offset, .size = size};
    context_.fn().vkCmdCopyBuffer(cb, from, to, 1, &region);
  });
}

std::expected<void, Refusal> VulkanKernelOps::write_tensor(const Tensor& tensor,
                                                           std::span<const std::byte> bytes) {
  if (auto ok = dense(tensor, bytes.size()); !ok) return ok;
  auto stage = Buffer::create(context_, memory_, bytes.size(), MemoryUse::Upload);
  if (!stage) return std::unexpected(std::move(stage.error()));
  std::memcpy(stage->mapped(), bytes.data(), bytes.size());
  return copy_now(stage->handle(), 0, detail::to_buffer(tensor.handle), tensor.offset, bytes.size());
}

std::expected<void, Refusal> VulkanKernelOps::read_tensor(const Tensor& tensor, std::span<std::byte> bytes) {
  if (auto ok = dense(tensor, bytes.size()); !ok) return ok;
  auto stage = Buffer::create(context_, memory_, bytes.size(), MemoryUse::Readback);
  if (!stage) return std::unexpected(std::move(stage.error()));
  if (auto ok = copy_now(detail::to_buffer(tensor.handle), tensor.offset, stage->handle(), 0, bytes.size());
      !ok)
    return ok;
  std::memcpy(bytes.data(), stage->mapped(), bytes.size());
  return {};
}

}  // namespace kirari::gpu::vk
