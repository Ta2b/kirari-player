// A ring slot (RGBA16 or RGB10A2 VkImage and its timeline semaphore, exported by render) imported into CUDA:
// a write surface and the semaphore, in the manner of mpv's CUDA interop (video/out/hwdec/hwdec_cuda_vk.c).
//
// The slot's descriptors belong to the ring: the import takes a copy (dup), because CUDA keeps the descriptor
// it is given.
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <expected>
#include <memory>

#include "core/ring.h"
#include "core/types.h"
#include "gpu/nvidia/io/ring_surface.h"

namespace kirari::gpu::cuda {

class ImportedSlot {
 public:
  // Refusal: a format other than RGBA16 or RGB10A2 UNORM, or a handle other than a descriptor
  // (FormatUnsupported), zero size (ShapeInvalid), import refused by CUDA (VendorCallFailed).
  static std::expected<std::unique_ptr<ImportedSlot>, Refusal> import(const RingSlotDesc& slot);
  ~ImportedSlot();
  ImportedSlot(const ImportedSlot&) = delete;
  ImportedSlot& operator=(const ImportedSlot&) = delete;

  const RingSlotDesc& desc() const { return desc_; }
  // The surface and its packing, for store_ring (pixel_kernels.cuh). In RGB10A2, the write is dithered (fixed
  // TPDF per pixel, ring_pack.h): without dithering, the LUT stack and the HDR expansion stretch the 10-bit
  // steps into bands.
  RingSurface surface() const {
    return {.object = surface_, .packing = packing_, .dither = packing_ == RingPacking::Rgb10a2};
  }
  // Waits on wait_value then, after the kernels queued in between, signals signal_value.
  std::expected<void, Refusal> wait(std::uint64_t value, cudaStream_t stream) const;
  std::expected<void, Refusal> signal(std::uint64_t value, cudaStream_t stream) const;

 private:
  explicit ImportedSlot(const RingSlotDesc& slot) : desc_(slot) {}

  RingSlotDesc desc_;
  cudaExternalMemory_t memory_ = nullptr;
  cudaMipmappedArray_t mipmaps_ = nullptr;
  cudaSurfaceObject_t surface_ = 0;
  RingPacking packing_ = RingPacking::Rgba16;
  cudaExternalSemaphore_t semaphore_ = nullptr;
};

}  // namespace kirari::gpu::cuda
