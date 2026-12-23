// RIFE's encoder on CUDA: four convolutions, an image in, the textures the assembly samples out
// (nets/rife/frames.h). One of stride 2 from the three planes to 16 channels, two that keep them, a
// transposed one back to the size of the image with 4 channels. C++20: read by nvcc too.
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <span>

#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/nets/rife/frames.h"

namespace kirari::gpu::cuda::rife {

class Encoder {
 public:
  virtual ~Encoder() = default;
  // Images of height × width, both even. The weights go through stream. Null on a CUDA error, or
  // cudaErrorInvalidValue if the layers are not those above.
  static std::unique_ptr<Encoder> create(std::span<const RifeNativeConv> layers, int height, int width,
                                         cudaStream_t stream, cudaError_t& error);

  virtual std::int64_t workspace_bytes() const = 0;
  // image: three planes in FP16.
  virtual cudaError_t run(cudaStream_t stream, const void* image, const Frame& to, void* workspace) const = 0;
};

}  // namespace kirari::gpu::cuda::rife
