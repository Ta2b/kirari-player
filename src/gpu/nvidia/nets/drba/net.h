// Sections: Coarse network; Batched encoder; Tail.
#pragma once

#include <memory>
#include <span>

#include "gpu/nvidia/nets/rife/net.h"

// --- Coarse network ---

namespace kirari::gpu::cuda {

// Blocks B0 and B1 of DistilDRBA at 1920 × 1088 / 4. The X/Y ports stay planar like the glue that precedes
// and follows the blocks.
class DrbaCoarseNative {
 public:
  virtual ~DrbaCoarseNative() = default;

  static std::unique_ptr<DrbaCoarseNative> create(int block, std::span<const RifeNativeConv> recipe,
                                                  cudaStream_t stream, cudaError_t& error);
  virtual cudaError_t enqueue(cudaStream_t stream, const void* input, void* output,
                              bool same_images) const = 0;
};

}  // namespace kirari::gpu::cuda

// --- Batched encoder ---

// DistilDRBA encoder in batches of three, for the 1920×1088 plan with a downscale of 4.

namespace kirari::gpu::cuda {

class DrbaBatchEncoder {
 public:
  virtual ~DrbaBatchEncoder() = default;

  // Builds the fixed plan and imports the ONNX weights. No reference engine.
  static std::unique_ptr<DrbaBatchEncoder> create(std::span<const RifeNativeConv> model, cudaStream_t stream,
                                                  cudaError_t& error);
  static std::size_t scratch_bytes();

  // Planar RGB inputs 480×272. Planar encoded outputs at scales 1, 1/2 and 1/4, three frames of 16 channels
  // each. The pointers designate the first encoded plane, after the nine RGB planes of the three frames.
  virtual cudaError_t enqueue(cudaStream_t stream, const void* input, void* full, void* half, void* quarter,
                              void* scratch) const = 0;
};

}  // namespace kirari::gpu::cuda

// --- Tail ---

// Last block of DistilDRBA v2 lite, from HWC8 X2 to the HWC8 flow and mask.

namespace kirari::gpu::cuda {

struct DrbaGlueParams;

class DrbaTailNative {
 public:
  virtual ~DrbaTailNative() = default;

  // float_sums: the eight residual 96 → 96 Convs (vertical Winograd F(2,3)) sum in f32 instead of f16, for
  // "Speed over precision" unchecked (gpu::kStrictPrecision).
  static std::unique_ptr<DrbaTailNative> create(std::span<const RifeNativeConv> layers, cudaStream_t stream,
                                                cudaError_t& error, bool float_sums = false);

  static constexpr int kOutputPitch = 24;

  // reuse designates the same frames, as in times_only. A glue is only fused with the narrow compact tile, on
  // the measurement card at 1920 × 1088 (compact_tile): elsewhere cudaErrorInvalidValue, nothing launched. If
  // planar is provided, the first 56 channels of X2 are read from these planes.
  virtual cudaError_t enqueue(cudaStream_t stream, const void* input, void* output, bool reuse,
                              const DrbaGlueParams* glue = nullptr, bool compact_tile = false,
                              const void* planar = nullptr) const = 0;
};

}  // namespace kirari::gpu::cuda
