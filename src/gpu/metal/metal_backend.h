// Native Metal 3/4 context, pipeline cache, indirect command graph, and Backend implementation
// for Apple Silicon (M1-M5).
// Provides zero-copy VideoToolbox CVMetalTextureCache ingest, MTLSharedEvent timeline sync,
// MTLHeap resident ring allocation, and MTLIndirectCommandBuffer graph replay.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "gpu/backend.h"

namespace kirari::gpu::metal {

struct MetalCapabilities {
  std::string device_name;
  bool simdgroup_half8x8 = false;
  bool indirect_command_buffers = false;
  bool metal4_tensors = false;
  std::uint64_t recommended_working_set_bytes = 0;
};

struct MetalDispatchSpec {
  std::string_view kernel_name;
  std::uint32_t grid_x = 1;
  std::uint32_t grid_y = 1;
  std::uint32_t grid_z = 1;
  std::uint32_t tg_x = 32;
  std::uint32_t tg_y = 1;
  std::uint32_t tg_z = 1;
  std::span<void* const> buffers{};
  const void* push_bytes = nullptr;
  std::size_t push_size = 0;
};

struct MetalFunctionConstant {
  std::uint32_t index = 0;
  std::uint32_t u32_value = 0;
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

  // Looks up or compiles and caches an MTLComputePipelineState keyed by kernel name + constants.
  std::expected<void*, Refusal> pipeline_for(std::string_view kernel_name,
                                             std::span<const MetalFunctionConstant> constants = {});

  // Prepares an MTLIndirectCommandBuffer for reusable compute graph replay (Metal CUDA Graphs).
  std::expected<void*, Refusal> create_indirect_graph(std::uint32_t max_dispatches);

  // Encodes a list of compute dispatches into an MTLIndirectCommandBuffer.
  std::expected<void, Refusal> encode_indirect_graph(void* icb,
                                                     std::span<const MetalDispatchSpec> dispatches);

  // Submits a previously encoded MTLIndirectCommandBuffer with MTLSharedEvent signaling.
  std::expected<std::uint64_t, Refusal> submit_indirect_graph(void* icb, std::uint32_t dispatch_count,
                                                              std::uint64_t wait_value = 0);

  // Opaque access to the Objective-C implementation for MetalBackend / MetalKernelOps.
  struct Impl;
  Impl* impl() const { return impl_; }

 private:
  MetalContext() = default;
  Impl* impl_ = nullptr;
  MetalCapabilities caps_;
};

// Creates a full kirari::gpu::Backend backed by native Metal 3/4 on Apple Silicon.
std::expected<std::unique_ptr<Backend>, Refusal> create_metal_backend(const BackendInit& init);

}  // namespace kirari::gpu::metal
