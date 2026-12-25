// Storage buffers: read and written by the kernels, source and target of transfers. Host upload and
// read-back: direct through the mapping for the Upload and Readback usages, through a staging buffer and an
// awaited submission (VkContext::run_once) for the Device usage.
#pragma once

#include <cstddef>
#include <expected>
#include <span>
#include <utility>

#include "core/types.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/refuse.h"
#include "gpu/vulkan/compute/vulkan.h"

namespace kirari::gpu::vk {

// A range of a buffer, as a kernel binds it. The buffer must outlive any recording that binds it.
struct BufferView {
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceSize offset = 0;
  VkDeviceSize size = 0;

  friend bool operator==(const BufferView&, const BufferView&) = default;
};

// The address of a view, for the kernels that reach their buffers without a binding (GL_EXT_buffer_reference,
// Recorder::dispatch_reaching); 0 for an empty view, or without Features::buffer_device_address.
VkDeviceAddress address_of(const VkContext& context, const BufferView& view);

class Buffer {
 public:
  // Refusal: FieldOutOfRange (zero size), those of MemoryAllocator::allocate, VulkanCallFailed.
  static std::expected<Buffer, Refusal> create(const VkContext& context, MemoryAllocator& memory,
                                               VkDeviceSize size, MemoryUse use);

  Buffer(Buffer&& other) noexcept;
  Buffer& operator=(Buffer&& other) noexcept;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer();

  VkBuffer handle() const { return buffer_; }
  VkDeviceSize size() const { return size_; }
  MemoryUse use() const { return use_; }
  // Host mapping of the Upload and Readback usages; nullptr for Device.
  std::byte* mapped() const { return use_ == MemoryUse::Device ? nullptr : allocation_.mapped(); }

  BufferView view() const { return {.buffer = buffer_, .offset = 0, .size = size_}; }
  // Refusal InputMismatch: empty range or outside the buffer.
  std::expected<BufferView, Refusal> view(VkDeviceSize offset, VkDeviceSize size) const;

 private:
  Buffer(const VkContext* context, VkBuffer buffer, Allocation allocation, VkDeviceSize size, MemoryUse use)
      : context_(context), buffer_(buffer), allocation_(std::move(allocation)), size_(size), use_(use) {}
  void destroy();

  const VkContext* context_ = nullptr;
  VkBuffer buffer_ = VK_NULL_HANDLE;
  Allocation allocation_;
  VkDeviceSize size_ = 0;
  MemoryUse use_ = MemoryUse::Device;
};

// Writes bytes at offset into the buffer. The GPU must neither read nor write this range during the upload.
// Device usage: a submission awaited on the host. Refusal InputMismatch outside the buffer.
Done upload(VkContext& context, MemoryAllocator& memory, const Buffer& buffer, VkDeviceSize offset,
            std::span<const std::byte> bytes);

// Reads out.size() bytes from offset. The GPU's writes must be complete (host wait on their submission).
// Device usage: a submission awaited on the host.
Done download(VkContext& context, MemoryAllocator& memory, const Buffer& buffer, VkDeviceSize offset,
              std::span<std::byte> out);
// The same bytes in a buffer that the host reads where it is mapped (MemoryUse::Readback).
std::expected<Buffer, Refusal> read_back(VkContext& context, MemoryAllocator& memory, const Buffer& buffer,
                                         VkDeviceSize offset, VkDeviceSize size);

}  // namespace kirari::gpu::vk
