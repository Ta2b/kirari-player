#include "gpu/vulkan/compute/buffer.h"

#include <cstring>
#include <format>
#include <string_view>
#include <utility>

namespace kirari::gpu::vk {
namespace {

constexpr VkBufferUsageFlags kUsage =
    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

Done check_range(const Buffer& buffer, VkDeviceSize offset, VkDeviceSize size, std::string_view what) {
  if (size == 0 || offset > buffer.size() || size > buffer.size() - offset) {
    return refuse(RefusalCode::InputMismatch, std::format("{}: {} B at offset {} of a buffer of {} B", what,
                                                          size, offset, buffer.size()));
  }
  return {};
}

}  // namespace

VkDeviceAddress address_of(const VkContext& context, const BufferView& view) {
  if (view.buffer == VK_NULL_HANDLE || !context.caps().enabled.buffer_device_address ||
      context.fn().vkGetBufferDeviceAddress == nullptr)
    return 0;
  const VkBufferDeviceAddressInfo info{.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
                                       .buffer = view.buffer};
  return context.fn().vkGetBufferDeviceAddress(context.device(), &info) + view.offset;
}

std::expected<Buffer, Refusal> Buffer::create(const VkContext& context, MemoryAllocator& memory,
                                              VkDeviceSize size, MemoryUse use) {
  if (size == 0) return refuse(RefusalCode::FieldOutOfRange, "buffer of 0 B");
  const VkBufferUsageFlags address = context.caps().enabled.buffer_device_address
                                         ? VkBufferUsageFlags{VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT}
                                         : 0;
  const VkBufferCreateInfo info{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                .size = size,
                                .usage = kUsage | address,
                                .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
  const DeviceFunctions& fn = context.fn();
  VkBuffer buffer = VK_NULL_HANDLE;
  if (auto ok = check(fn.vkCreateBuffer(context.device(), &info, nullptr, &buffer), "vkCreateBuffer"); !ok) {
    return std::unexpected(ok.error());
  }
  VkMemoryRequirements requirements{};
  fn.vkGetBufferMemoryRequirements(context.device(), buffer, &requirements);
  auto allocation = memory.allocate(requirements, use, Tiling::Linear);
  if (!allocation) {
    fn.vkDestroyBuffer(context.device(), buffer, nullptr);
    return std::unexpected(allocation.error());
  }
  if (auto ok =
          check(fn.vkBindBufferMemory(context.device(), buffer, allocation->memory(), allocation->offset()),
                "vkBindBufferMemory");
      !ok) {
    fn.vkDestroyBuffer(context.device(), buffer, nullptr);
    return std::unexpected(ok.error());
  }
  return Buffer(&context, buffer, std::move(*allocation), size, use);
}

Buffer::Buffer(Buffer&& other) noexcept
    : context_(other.context_),
      buffer_(std::exchange(other.buffer_, VK_NULL_HANDLE)),
      allocation_(std::move(other.allocation_)),
      size_(other.size_),
      use_(other.use_) {}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
  if (this != &other) {
    destroy();
    context_ = other.context_;
    buffer_ = std::exchange(other.buffer_, VK_NULL_HANDLE);
    allocation_ = std::move(other.allocation_);
    size_ = other.size_;
    use_ = other.use_;
  }
  return *this;
}

Buffer::~Buffer() {
  destroy();
}

void Buffer::destroy() {
  if (buffer_ != VK_NULL_HANDLE && !context_->stalled()) {
    context_->fn().vkDestroyBuffer(context_->device(), buffer_, nullptr);
    context_->destroyed().note(handle_word(buffer_));
  }
  buffer_ = VK_NULL_HANDLE;
  allocation_ = Allocation();
}

std::expected<BufferView, Refusal> Buffer::view(VkDeviceSize offset, VkDeviceSize size) const {
  if (auto ok = check_range(*this, offset, size, "buffer view"); !ok) return std::unexpected(ok.error());
  return BufferView{.buffer = buffer_, .offset = offset, .size = size};
}

Done upload(VkContext& context, MemoryAllocator& memory, const Buffer& buffer, VkDeviceSize offset,
            std::span<const std::byte> bytes) {
  if (auto ok = check_range(buffer, offset, bytes.size(), "host upload"); !ok) return ok;
  if (buffer.mapped() != nullptr) {
    std::memcpy(buffer.mapped() + offset, bytes.data(), bytes.size());
    return {};
  }
  auto staging = Buffer::create(context, memory, bytes.size(), MemoryUse::Upload);
  if (!staging) return std::unexpected(staging.error());
  std::memcpy(staging->mapped(), bytes.data(), bytes.size());
  const DeviceFunctions& fn = context.fn();
  return context.run_once([&](VkCommandBuffer cb) {  // run_once places the barriers
    const VkBufferCopy region{.srcOffset = 0, .dstOffset = offset, .size = bytes.size()};
    fn.vkCmdCopyBuffer(cb, staging->handle(), buffer.handle(), 1, &region);
  });
}

Done download(VkContext& context, MemoryAllocator& memory, const Buffer& buffer, VkDeviceSize offset,
              std::span<std::byte> out) {
  if (buffer.mapped() != nullptr) {
    if (auto ok = check_range(buffer, offset, out.size(), "host read"); !ok) return ok;
    std::memcpy(out.data(), buffer.mapped() + offset, out.size());
    return {};
  }
  const auto staging = read_back(context, memory, buffer, offset, out.size());
  if (!staging) return std::unexpected(staging.error());
  std::memcpy(out.data(), staging->mapped(), out.size());
  return {};
}

std::expected<Buffer, Refusal> read_back(VkContext& context, MemoryAllocator& memory, const Buffer& buffer,
                                         VkDeviceSize offset, VkDeviceSize size) {
  if (auto ok = check_range(buffer, offset, size, "host read"); !ok) return std::unexpected(ok.error());
  auto staging = Buffer::create(context, memory, size, MemoryUse::Readback);
  if (!staging) return staging;
  const DeviceFunctions& fn = context.fn();
  auto copied = context.run_once([&](VkCommandBuffer cb) {  // run_once places the barriers
    const VkBufferCopy region{.srcOffset = offset, .dstOffset = 0, .size = size};
    fn.vkCmdCopyBuffer(cb, buffer.handle(), staging->handle(), 1, &region);
  });
  if (!copied) return std::unexpected(copied.error());
  return staging;
}

}  // namespace kirari::gpu::vk
