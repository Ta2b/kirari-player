// The residual layers of the interpolation networks, y = PReLU(x + β · 3×3(x)), one after the other
// (docs/engines.md, "Residual layers"): RIFE, DistilDRBA and GMFSS's IFNet have them by runs of eight. At 128
// and 192 channels, the first blocks, the kernel (residual_direct.cuh) adds in f32 after the tensor cores,
// more precise than those of kernels/conv/plan.h. At 32, 64 and 96 (residual.cuh), Winograd in f16: whoever
// asks for precision (gpu::kStrictPrecision) keeps the f32 kernels there. C++20: read by nvcc too.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <memory>
#include <span>

#include "gpu/nvidia/kernels/conv/layer.h"

namespace kirari::gpu::cuda::residual {

// Whether a chain holds this layer: a residual one of 32, 64, 96, 128 or 192 channels, with the same slope,
// at most 1, for all of them. fast: also those whose sums are in f16.
bool takes(const RifeNativeConv& layer, bool fast);

// Layers of the same shape on images of height × width, between two tensors that take turns. The chain owns
// them: around each lies a frame of zeros, made at the creation, that no launch writes. The layer before the
// chain writes its input, the one after reads its output, by pixels (NHWC): only the pixels of the image,
// with a gap from the end of a row to the start of the next.
class Chain {
 public:
  virtual ~Chain() = default;
  // The weights and the zeros go through stream. Null on a CUDA error, or cudaErrorInvalidValue if takes()
  // refuses a layer.
  static std::unique_ptr<Chain> create(std::span<const RifeNativeConv> layers, int height, int width,
                                       cudaStream_t stream, cudaError_t& error);

  virtual __half* input() const = 0;
  virtual const __half* output() const = 0;
  virtual int gap() const = 0;  // in pixels
  virtual cudaError_t run(cudaStream_t stream) const = 0;
};

}  // namespace kirari::gpu::cuda::residual
