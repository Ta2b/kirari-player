// The assembly of DistilDRBA on CUDA: a block's input (kernels/spec/drba_fused.h) and its first convolution,
// a 3 × 3 of stride 2, in one launch, the input never written. Half of its products do not depend on the
// instant: the glue makes them once for three images and keeps their sums. C++20: read by nvcc too.
#pragma once

#include <array>
#include <cuda_runtime_api.h>
#include <memory>

#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/nets/drba/frames.h"
#include "gpu/nvidia/nets/rife/tables.h"

namespace kirari::gpu::cuda::drba {

class Glue {
 public:
  using Trio = std::array<const Frame*, kImages>;  // in the order of time
  virtual ~Glue() = default;
  // conv: of the block, from 58 channels to 96 for the first, from 109 to 64 then to 48 for the next ones.
  // height × width: of its output. The weights go through stream. Null on a CUDA error, or
  // cudaErrorInvalidValue if no kernel does it.
  static std::unique_ptr<Glue> create(const RifeNativeConv& conv, int block, int height, int width,
                                      cudaStream_t stream, cudaError_t& error);
  // Before the first instant of three images.
  virtual cudaError_t prepare(cudaStream_t stream, const Trio& images) const = 0;
  // time: the instant, from the first image, 0, to the last one, 1, an FP16 value on the card. tables: of the
  // block before, at the size of its flow. out: halves by pixel.
  virtual cudaError_t run(cudaStream_t stream, const Trio& images, const void* time,
                          const rife::Tables& tables, void* out) const = 0;
};

}  // namespace kirari::gpu::cuda::drba
