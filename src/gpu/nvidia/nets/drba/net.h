// The dedicated CUDA kernels of fused DistilDRBA v2 lite at 1920 × 1088 with a downscale of 4
// (DrbaFusedEngine::load_cuda): the batched encoder, blocks B0 and B1, and the last block. Reference: the
// pieces of the DistilDRBA ONNX graph (onnx/drba_split.h), checked against the Vulkan engine
// (drba_fused_test.cpp) and per piece (drba_native_kernel_test.cpp). Sections: Coarse network; Batched
// encoder; Tail.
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

  // fast: the eight residual 96 → 96 Convs in f16 sums (kernels/conv/residual.h), otherwise in f32 (the
  // kernel of kernels/conv/plan.h).
  static std::unique_ptr<DrbaTailNative> create(std::span<const RifeNativeConv> layers, bool fast,
                                                cudaStream_t stream, cudaError_t& error);

  static constexpr int kOutputPitch = 24;

  // The block from X1's output through the glue fused into its first Conv (glue: X2's sources, at 1920 ×
  // 1088; otherwise cudaErrorInvalidValue, nothing launched). reuse designates the same frames, as in
  // times_only: the fixed chunks' fragments are read back from the cache.
  virtual cudaError_t enqueue(cudaStream_t stream, void* output, bool reuse,
                              const DrbaGlueParams& glue) const = 0;
};

}  // namespace kirari::gpu::cuda
