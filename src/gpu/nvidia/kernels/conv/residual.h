// The residual layers of the interpolation networks, y = PReLU(x + β · 3×3(x)), one after the other
// (docs/cuda-kernels.md, "Residual layers"): RIFE, DistilDRBA and GMFSS's IFNet have them by runs of eight.
// At 128 and 192 channels, the first blocks, the kernel (residual_direct.cuh) adds in f32 after the tensor
// cores, more precise than those of kernels/conv/plan.h. At 32, 64 and 96 (residual.cuh), Winograd in f16.
// C++20: read by nvcc too.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <memory>
#include <span>

#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/discard.h"

namespace kirari::gpu::cuda::residual {

// Whether a chain holds this layer: a residual one of 32, 64, 96, 128 or 192 channels, with the same slope,
// at most 1, for all of them.
bool takes(const RifeNativeConv& layer);

// Layers of the same shape on images of height × width, between two tensors that take turns. The chain owns
// them: around each image lies a frame of zeros, made at the creation, that no launch writes. The layer
// before the chain writes its input, the one after reads its output, by pixels (NHWC): only the pixels of the
// images, with gaps between them.
class Chain {
 public:
  virtual ~Chain() = default;
  // images: how many a launch does; only one, but at 96 channels. The weights and the zeros go through
  // stream. Null on a CUDA error, or cudaErrorInvalidValue if no kernel does the layers.
  static std::unique_ptr<Chain> create(std::span<const RifeNativeConv> layers, int height, int width,
                                       int images, cudaStream_t stream, cudaError_t& error);

  virtual __half* input() const = 0;
  virtual const __half* output() const = 0;
  virtual Gaps gaps() const = 0;
  // dead: what nobody reads any more, the input of the layer before the chain for example.
  virtual cudaError_t run(cudaStream_t stream, const Dead& dead) const = 0;
  // Of the tensors that the layers write, one after the other.
  virtual std::int64_t bytes() const = 0;
  // What the layers leave for a launch that comes after them to throw away: the tensor that does not hold the
  // output, dead at once; the output, once read. Nothing if there are several images.
  virtual Dead aside() const = 0;
  virtual Dead spent() const = 0;
};

}  // namespace kirari::gpu::cuda::residual
