// The second convolution of a block of the interpolation networks (docs/engines.md, "Second convolutions and
// heads"): 3 × 3 of stride 2 to twice as many channels, and its activation. RIFE, DistilDRBA and GMFSS's
// IFNet have one before each run of residual layers. C++20: read by nvcc too.
#pragma once

#include <cuda_runtime_api.h>
#include <memory>

#include "gpu/nvidia/kernels/conv/layer.h"

namespace kirari::gpu::cuda {

class Down {
 public:
  virtual ~Down() = default;
  // Whether a kernel does this layer: 16, 32, 48, 64 or 96 inputs once padded to a multiple of 16, twice as
  // many outputs, the same slope, at most 1, for all of them.
  static bool takes(const RifeNativeConv& layer);
  // height × width: of the output, half of the input's. The weights go through stream. Null on a CUDA error,
  // or cudaErrorInvalidValue if takes() refuses the layer.
  static std::unique_ptr<Down> create(const RifeNativeConv& layer, int height, int width, cudaStream_t stream,
                                      cudaError_t& error);
  // in and out: halves by pixel, all the channels; gap: the pixels of out between a row and the next.
  virtual cudaError_t run(cudaStream_t stream, const void* in, void* out, int gap) const = 0;
};

}  // namespace kirari::gpu::cuda
