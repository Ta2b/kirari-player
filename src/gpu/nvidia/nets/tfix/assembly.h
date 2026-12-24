// The first step of the blocks of TemporalFix on CUDA (docs/temporalfix.md): the input of a block for some of
// the supports and its first convolution, a 3 × 3 of stride 2, in one launch (nets/tfix/assembly.cuh).
// C++20: read by nvcc too.
#pragma once

#include <cuda_runtime_api.h>
#include <memory>

#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/discard.h"
#include "gpu/nvidia/nets/tfix/window.h"

namespace kirari::gpu::cuda::tfix {

class Assembly {
 public:
  virtual ~Assembly() = default;
  // conv: the first layer of the block. The weights go through stream. Null on a CUDA error, or
  // cudaErrorInvalidValue if this layer is not the one that the block has, with the same slope, at most 1,
  // for all its outputs.
  static std::unique_ptr<Assembly> create(int block, const RifeNativeConv& conv, cudaStream_t stream,
                                          cudaError_t& error);
  // The supports [first, first + supports). out: halves by pixel, all the outputs, from the first of them on.
  // The flow that the block is given goes to its place for the blocks 1 and 2, which read the middle frame as
  // launch_centre lays it out. dead: what the launches before have finished with, and this one does not
  // touch.
  virtual cudaError_t run(cudaStream_t stream, const Places& places, int first, int supports, void* out,
                          const Dead& dead) const = 0;
};

}  // namespace kirari::gpu::cuda::tfix
