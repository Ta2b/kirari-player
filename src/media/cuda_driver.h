// CUDA driver loaded at run time (libcuda.so.1, nvcuda.dll): the player starts without CUDA. Only what media
// expects from it: find the render device by its UUID, create the non-blocking decode stream, record one
// event per image; and what the export expects from it: retain the primary context, import its buffers'
// Vulkan memory into it and copy it into NVENC's images, without a host readback. Does not run without an
// NVIDIA GPU.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <vector>

#include "core/types.h"
#include "media/frame_data.h"

namespace kirari::media {

using CudaUuid = std::array<std::uint8_t, 16>;

// Retained primary context (cuDevicePrimaryCtxRetain), released by the last owner.
struct PrimaryContext {
  std::uintptr_t context = 0;  // CUcontext
  std::shared_ptr<const void> owner;
};

// Memory of another API imported into a context, seen through its device address; the last owner unmaps it
// then releases it (cuMemFree, cuDestroyExternalMemory).
struct ImportedMemory {
  std::uintptr_t pointer = 0;  // CUdeviceptr of the first byte requested
  std::shared_ptr<const void> owner;
};

// The library is only unloaded if a symbol is missing, before cuInit. Once cuInit is called, it stays loaded
// until the process ends, even after the last CudaDriver:
// - cuInit starts the driver's threads (cuda-EvtHandlr…) and installs its end-of-process handlers; NVIDIA
//   does not support unloading after that, and these threads would run on unmapped code;
// - FFmpeg (hwcontext_cuda, nvdec) and our kernels share the same driver and the same primary context,
//   each through its own dlopen: our reference avoids a full cuInit at each reopening of the decoder;
// - LeakSanitizer only names an internal driver leak if its library is still loaded at exit; unloaded, the
//   leak becomes "<unknown module>" and tools/ci/lsan.supp no longer suppresses it.
// Each load() adds a reference to dlopen's count, at no other cost.
class CudaDriver : public std::enable_shared_from_this<CudaDriver> {
 public:
  // Named refusal if the library or a symbol is missing, or if cuInit fails.
  static std::expected<std::shared_ptr<CudaDriver>, Refusal> load();
  ~CudaDriver();
  CudaDriver(const CudaDriver&) = delete;
  CudaDriver& operator=(const CudaDriver&) = delete;

  // Ordinal of the device whose UUID equals the render device's.
  std::expected<int, Refusal> ordinal_of(const CudaUuid& uuid) const;
  // UUID of each device, in ordinal order.
  std::expected<std::vector<CudaUuid>, Refusal> uuids() const;
  // Primary context of the device (CUcontext), the one FFmpeg takes over with AV_CUDA_USE_PRIMARY_CONTEXT.
  // Read without retaining it: it only lives as long as another user retains it.
  std::expected<std::uintptr_t, Refusal> primary_context(int ordinal) const;
  // The same, retained as long as its owner lives: for a user that outlives FFmpeg (the export releases its
  // CUDA buffers after the encoder).
  std::expected<PrimaryContext, Refusal> retain_primary(int ordinal) const;

  // Exported Vulkan memory (POSIX descriptor, or NT HANDLE under Windows) imported into the context: handle
  // designates size bytes, of which [offset, offset + bytes) are returned through their address. The
  // descriptor is duplicated (CUDA takes its own); the HANDLE is read as is. A dedicated Vulkan allocation
  // (VkMemoryDedicatedAllocateInfo) is signaled by dedicated. Refused: HwDecodeUnavailable (naming the call),
  // IoFailed (dup).
  std::expected<ImportedMemory, Refusal> import_memory(std::uintptr_t context, std::uintptr_t handle,
                                                       std::size_t size, std::size_t offset,
                                                       std::size_t bytes, bool dedicated) const;

  // CU_STREAM_NON_BLOCKING stream in the given context (CUcontext).
  std::expected<std::uintptr_t, Refusal> create_stream(std::uintptr_t context) const;
  void destroy_stream(std::uintptr_t context, std::uintptr_t stream) const;

  // End-of-copy events of a context, reused: creating then destroying one CUevent per image would cost two
  // driver calls, each under cuCtxPushCurrent. An image's event goes back to the pool when its last copy
  // drops; a wait already queued (cuStreamWaitEvent) refers to the recording of its moment, never to the next
  // one. The pool lives as long as it or an image holds it, then destroys its events in the context.
  class EventPool;
  static constexpr std::size_t kMaxFreeEvents = 64;
  std::shared_ptr<EventPool> event_pool(std::uintptr_t context) const;
  // Pool event recorded on the stream, returned to the pool with the last owner.
  std::expected<ReadyEvent, Refusal> record(const std::shared_ptr<EventPool>& pool,
                                            std::uintptr_t stream) const;
  // Events the pool has created since its creation.
  static std::size_t created(const EventPool& pool);

  // Device-to-device copy launched on the stream (cuMemcpy2DAsync): height rows of width_bytes bytes, from
  // src (rows src_pitch apart) to dst (dst_pitch).
  std::expected<void, Refusal> copy_2d(std::uintptr_t context, std::uintptr_t stream, std::uintptr_t dst,
                                       std::size_t dst_pitch, std::uintptr_t src, std::size_t src_pitch,
                                       std::size_t width_bytes, std::size_t height) const;
  // Waits for the end of everything the stream launched.
  std::expected<void, Refusal> synchronize(std::uintptr_t context, std::uintptr_t stream) const;

  struct Api;  // the driver's function table, defined in the .cpp

 private:
  explicit CudaDriver(std::unique_ptr<Api> api);

  std::unique_ptr<Api> api_;
};

}  // namespace kirari::media
