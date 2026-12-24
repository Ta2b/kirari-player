// The second convolution of a block of the interpolation networks and of TemporalFix (docs/cuda-kernels.md,
// "Second convolutions and heads"): 3 × 3 of stride 2 to twice as many channels, and its activation. RIFE,
// DistilDRBA, GMFSS's IFNet and TemporalFix have one before each run of residual layers. C++20: read by nvcc
// too.
#pragma once

#include <cuda_runtime_api.h>
#include <memory>

#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/discard.h"

namespace kirari::gpu::cuda {

class Down {
 public:
  virtual ~Down() = default;
  // Whether a kernel does this layer: 24 inputs, or 16, 32, 48, 64 or 96 once padded to a multiple of 16,
  // twice as many outputs, the same slope, at most 1, for all of them.
  static bool takes(const RifeNativeConv& layer);
  // height × width: of the input; the output has half of both, rounded up. images: how many a launch does,
  // one after the other in memory; only one, of even sizes, for 16, 64 or 96 inputs. The weights go through
  // stream. Null on a CUDA error, or cudaErrorInvalidValue if no kernel does it.
  static std::unique_ptr<Down> create(const RifeNativeConv& layer, int height, int width, int images,
                                      cudaStream_t stream, cudaError_t& error);
  // in and out: halves by pixel, all the channels; gaps: of out; dead: what nobody reads any more.
  virtual cudaError_t run(cudaStream_t stream, const void* in, void* out, const Gaps& gaps,
                          const Dead& dead) const = 0;
};

}  // namespace kirari::gpu::cuda
