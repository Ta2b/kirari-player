// The last convolutions of TemporalFix's blocks (docs/temporalfix.md): 3 × 3, without activation. C++20: read
// by nvcc too.
#pragma once

#include <cuda_runtime_api.h>
#include <memory>
#include <span>

#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/discard.h"

namespace kirari::gpu::cuda {

class Plain {
 public:
  virtual ~Plain() = default;
  // order: the output of the layer that each half of a point holds, −1 for a zero. height × width: of an
  // image. images: how many a launch does, one after the other in memory. The weights go through stream. Null
  // on a CUDA error, or cudaErrorInvalidValue if no kernel does this: they go from 48 channels to eight
  // halves, and from 64 or 96 to sixteen.
  static std::unique_ptr<Plain> create(const RifeNativeConv& layer, std::span<const int> order, int height,
                                       int width, int images, cudaStream_t stream, cudaError_t& error);
  // in: halves by pixel, all the channels; gaps: of in, which is read as far as kReadAround bytes around.
  // dead: what the launches before have finished with, and this one does not touch.
  virtual cudaError_t run(cudaStream_t stream, const void* in, const Gaps& gaps, void* out,
                          const Dead& dead) const = 0;
};

}  // namespace kirari::gpu::cuda
