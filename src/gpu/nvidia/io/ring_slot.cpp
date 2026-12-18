#include "gpu/nvidia/io/ring_slot.h"

#include <format>

#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/cuda_warn.h"

#ifndef _WIN32
#include <unistd.h>
#endif

namespace kirari::gpu::cuda {
namespace {

#ifdef _WIN32
// Under Windows, CUDA does not take the NT HANDLE: the ring's one serves as is, closed by the ring.
constexpr HandleKind kKind = HandleKind::OpaqueWin32;
#else
constexpr HandleKind kKind = HandleKind::OpaqueFd;
// Copy of an exported descriptor, which CUDA will take over; -1 if dup fails.
int duplicate(const ExportedHandle& handle) {
  return dup(static_cast<int>(handle.value));
}
#endif

}  // namespace

std::expected<std::unique_ptr<ImportedSlot>, Refusal> ImportedSlot::import(const RingSlotDesc& slot) {
  const bool ten_bits = slot.format == RingFormat::Rgb10a2Unorm;
  if (slot.format != RingFormat::Rgba16Unorm && !ten_bits) {
    return refuse(RefusalCode::FormatUnsupported,
                  std::format("slot {} : seuls RGBA16 et RGB10A2 UNORM sont importés", slot.index));
  }
  if (slot.memory.kind != kKind || slot.semaphore_handle.kind != kKind) {
    return refuse(RefusalCode::FormatUnsupported,
                  std::format("slot {} : poignées exportées du système attendues", slot.index));
  }
  if (slot.width <= 0 || slot.height <= 0 || slot.memory_size == 0) {
    return refuse(RefusalCode::ShapeInvalid, std::format("slot {} : taille nulle", slot.index));
  }
  std::unique_ptr<ImportedSlot> imported(new ImportedSlot(slot));
  imported->packing_ = ten_bits ? RingPacking::Rgb10a2 : RingPacking::Rgba16;

  // Memory and mapped image, with or without the "dedicated" flag. The ring's images come from libplacebo,
  // often dedicated: CUDA then wants the flag. A suballocated image (non-zero offset, or shared allocation)
  // accepts it at import and refuses the mapping (cudaErrorInvalidValue): everything is redone without it.
  cudaExternalMemoryMipmappedArrayDesc array{};
  array.offset = slot.memory_offset;
  // RGB10A2: CUDA's 1010102 format; the kernels only do raw 32-bit writes there (store_ring), an array of
  // unsigned 32-bit values serves as the fallback if the driver refuses this format.
  array.formatDesc =
      ten_bits ? cudaCreateChannelDesc(10, 10, 10, 2, cudaChannelFormatKindUnsignedNormalized1010102)
               : cudaCreateChannelDesc(16, 16, 16, 16, cudaChannelFormatKindUnsigned);
  array.extent = cudaExtent{.width = static_cast<std::size_t>(slot.width),
                            .height = static_cast<std::size_t>(slot.height),
                            .depth = 0};
  array.flags = cudaArraySurfaceLoadStore;
  array.numLevels = 1;
  const auto map = [&](unsigned int flags) -> std::expected<void, Refusal> {
    cudaExternalMemoryHandleDesc memory{};
    memory.size = slot.memory_size;
    memory.flags = flags;
#ifdef _WIN32
    memory.type = cudaExternalMemoryHandleTypeOpaqueWin32;
    memory.handle.win32.handle = reinterpret_cast<void*>(slot.memory.value);
    if (const cudaError_t e = cudaImportExternalMemory(&imported->memory_, &memory); e != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      imported->memory_ = nullptr;
      return std::unexpected(cuda_refusal(e, "cudaImportExternalMemory"));
    }
#else
    memory.type = cudaExternalMemoryHandleTypeOpaqueFd;
    memory.handle.fd = duplicate(slot.memory);
    if (memory.handle.fd < 0)
      return refuse(RefusalCode::IoFailed, std::format("slot {} : dup de la mémoire", slot.index));
    if (const cudaError_t e = cudaImportExternalMemory(&imported->memory_, &memory); e != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      close(memory.handle.fd);  // taken by CUDA only on success
      imported->memory_ = nullptr;
      return std::unexpected(cuda_refusal(e, "cudaImportExternalMemory"));
    }
#endif
    if (const cudaError_t e =
            cudaExternalMemoryGetMappedMipmappedArray(&imported->mipmaps_, imported->memory_, &array);
        e != cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      imported->mipmaps_ = nullptr;
      // Also closes the descriptor taken at import.
      cuda_warn(cudaDestroyExternalMemory(imported->memory_), "cudaDestroyExternalMemory");
      imported->memory_ = nullptr;
      return std::unexpected(cuda_refusal(e, "cudaExternalMemoryGetMappedMipmappedArray"));
    }
    return {};
  };
  const auto map_any = [&]() -> std::expected<void, Refusal> {
    // The "dedicated" flag only if Vulkan really dedicated it: on a shared page of a block (offset 0
    // included), the Windows driver accepts the dedicated mapping and lays out the image's tiles wrongly
    // (vertical bands under SPAN, as soon as the ring is smaller than 2160 rows).
    if (slot.dedicated && slot.memory_offset == 0 && map(cudaExternalMemoryDedicated)) return {};
    return map(0);
  };
  if (auto ok = map_any(); !ok) {
    if (!ten_bits) return std::unexpected(ok.error());
    array.formatDesc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindUnsigned);
    if (auto again = map_any(); !again) return std::unexpected(again.error());
  }
  cudaArray_t level = nullptr;
  if (auto ok =
          cuda_check(cudaGetMipmappedArrayLevel(&level, imported->mipmaps_, 0), "cudaGetMipmappedArrayLevel");
      !ok) {
    return std::unexpected(ok.error());
  }
  cudaResourceDesc resource{};
  resource.resType = cudaResourceTypeArray;
  resource.res.array.array = level;
  if (auto ok =
          cuda_check(cudaCreateSurfaceObject(&imported->surface_, &resource), "cudaCreateSurfaceObject");
      !ok) {
    return std::unexpected(ok.error());
  }

  cudaExternalSemaphoreHandleDesc semaphore{};
#ifdef _WIN32
  semaphore.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreWin32;
  semaphore.handle.win32.handle = reinterpret_cast<void*>(slot.semaphore_handle.value);
  if (const cudaError_t error = cudaImportExternalSemaphore(&imported->semaphore_, &semaphore);
      error != cudaSuccess)
    return std::unexpected(cuda_refusal(error, "cudaImportExternalSemaphore"));
#else
  semaphore.type = cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd;
  semaphore.handle.fd = duplicate(slot.semaphore_handle);
  if (semaphore.handle.fd < 0) {
    return refuse(RefusalCode::IoFailed, std::format("slot {} : dup du sémaphore", slot.index));
  }
  if (const cudaError_t error = cudaImportExternalSemaphore(&imported->semaphore_, &semaphore);
      error != cudaSuccess) {
    close(semaphore.handle.fd);
    return std::unexpected(cuda_refusal(error, "cudaImportExternalSemaphore"));
  }
#endif
  return imported;
}

ImportedSlot::~ImportedSlot() {
  if (semaphore_ != nullptr) cudaDestroyExternalSemaphore(semaphore_);
  if (surface_ != 0) cudaDestroySurfaceObject(surface_);
  if (mipmaps_ != nullptr) cudaFreeMipmappedArray(mipmaps_);
  if (memory_ != nullptr) cudaDestroyExternalMemory(memory_);
}

std::expected<void, Refusal> ImportedSlot::wait(std::uint64_t value, cudaStream_t stream) const {
  cudaExternalSemaphoreWaitParams params{};
  params.params.fence.value = value;
  return cuda_check(cudaWaitExternalSemaphoresAsync(&semaphore_, &params, 1, stream),
                    "cudaWaitExternalSemaphoresAsync");
}

std::expected<void, Refusal> ImportedSlot::signal(std::uint64_t value, cudaStream_t stream) const {
  cudaExternalSemaphoreSignalParams params{};
  params.params.fence.value = value;
  if (auto ok = cuda_check(cudaSignalExternalSemaphoresAsync(&semaphore_, &params, 1, stream),
                           "cudaSignalExternalSemaphoresAsync");
      !ok)
    return ok;
  // Under Windows (WDDM), CUDA keeps the launches in a software batch until the next call that forces the
  // submission: the signal would leave with the next frame, one frame too late for the screen, which drops
  // it. The stream query pushes the batch to the GPU without waiting; no effect under Linux. Its answer
  // (ready or not yet) says nothing useful here. The signal is already queued: only a sticky error (lost
  // context) makes the write fail; an error of another call left pending on this thread (a profile
  // measurement not read back) is cleared, the frame is good.
  const cudaError_t pushed = cudaStreamQuery(stream);
  if (pushed == cudaSuccess || pushed == cudaErrorNotReady) return {};
  if (sticky(pushed)) return cuda_check(pushed, "cudaStreamQuery");
  if (const cudaError_t lost = clear_error(); lost != cudaSuccess)
    return std::unexpected(lost_refusal(lost, "cudaStreamQuery"));
  return {};
}

}  // namespace kirari::gpu::cuda
