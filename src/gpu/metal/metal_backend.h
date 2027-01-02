// Native Metal 3/4 context foundation for Apple Silicon (docs/metal-backend-plan.md).
// Provides zero-copy VideoToolbox CVMetalTextureCache ingest, MTLSharedEvent timeline sync,
// MTLHeap resident ring allocation, and MTLIndirectCommandBuffer graph replay.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <string>

#include "gpu/backend.h"

namespace kirari::gpu::metal {

struct MetalCapabilities {
  std::string device_name;
  bool simdgroup_half8x8 = false;
  bool indirect_command_buffers = false;
  bool metal4_tensors = false;
  std::uint64_t recommended_working_set_bytes = 0;
};

class MetalContext {
 public:
  static std::expected<MetalContext*, Refusal> create(std::string_view metallib_path);
  ~MetalContext();

  MetalContext(const MetalContext&) = delete;
  MetalContext& operator=(const MetalContext&) = delete;

  const MetalCapabilities& caps() const { return caps_; }

  // Allocates a resident ring buffer from the private/shared MTLHeap.
  std::expected<void*, Refusal> alloc_ring_buffer(std::size_t bytes, bool host_visible);

  // Advances and signals the MTLSharedEvent timeline value (equivalent to VkSemaphore timeline).
  std::uint64_t next_ticket();
  bool wait_ticket(std::uint64_t ticket, std::uint64_t timeout_ns);

  // Prepares an MTLIndirectCommandBuffer for reusable compute graph replay (Metal CUDA Graphs).
  std::expected<void*, Refusal> create_indirect_graph(std::uint32_t max_dispatches);

 private:
  MetalContext() = default;
  struct Impl;
  Impl* impl_ = nullptr;
  MetalCapabilities caps_;
};

}  // namespace kirari::gpu::metal
