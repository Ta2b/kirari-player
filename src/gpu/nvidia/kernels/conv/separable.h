// The separable residual layers of TemporalFix's blocks (docs/temporalfix.md), y = LeakyReLU(x + β · W ·
// d(x)): d, a 3 × 3 for each channel, then W, the products between channels, and the biases. C++20: read by
// nvcc too.
#pragma once

#include <cuda_runtime_api.h>
#include <memory>

#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/discard.h"

namespace kirari::gpu::cuda {

class Separable {
 public:
  virtual ~Separable() = default;
  // Whether a kernel does this layer: 48 or 64 channels, with the same slope, at most 1, for all of them.
  static bool takes(const RifeNativeConv& layer);
  // height × width: of an image. images: how many a launch does, one after the other in memory. The weights
  // go through stream. Null on a CUDA error, or cudaErrorInvalidValue if takes() refuses the layer.
  static std::unique_ptr<Separable> create(const RifeNativeConv& layer, int height, int width, int images,
                                           cudaStream_t stream, cudaError_t& error);
  // in and out: halves by pixel, all the channels; two different places. in is read as far as kReadAround
  // bytes around. dead: what the launches before have finished with, and this one does not touch.
  virtual cudaError_t run(cudaStream_t stream, const void* in, void* out, const Dead& dead) const = 0;
};

}  // namespace kirari::gpu::cuda
