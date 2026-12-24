// RIFE's assembly (docs/cuda-kernels.md): the input of a block and the first convolution of that block, in
// one launch. The input itself, up to 28 channels at full size, is never written: its points go from the
// texture units to the products through shared memory (nets/rife/glue.cuh). C++20: read by nvcc too.
#pragma once

#include <cuda_runtime_api.h>
#include <memory>

#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/discard.h"
#include "gpu/nvidia/nets/rife/frames.h"
#include "gpu/nvidia/nets/rife/tables.h"

namespace kirari::gpu::cuda::rife {

// The way of a launch over the image: by so many parts, all its blocks in the same one, from the left or from
// the right.
struct Walk {
  int parts = 1;
  bool back = false;
};

class Glue {
 public:
  virtual ~Glue() = default;
  // conv: the first convolution of a block; reduce: the reduction of that block; before: that of the block
  // before, 0 for the first one. Those of the two networks: 8 8 4 2 1 (RIFE 4.25) and 8 4 2 1 (4.22 lite).
  // The weights go through stream. Null on a CUDA error, or cudaErrorInvalidValue if no kernel does it.
  static std::unique_ptr<Glue> create(const RifeNativeConv& conv, int reduce, int before, cudaStream_t stream,
                                      cudaError_t& error);

  struct Inputs {
    const Frame* a = nullptr;
    const Frame* b = nullptr;
    const void* time = nullptr;  // the instant, one half
    Tables tables;
    const void* masks[kFlowTables] = {};  // GMFSS: the mask of each table of flows, instead of tables.mask
    Dead dead{};                          // what nobody reads any more
    Walk walk{};
  };
  // Images of height × width. out: conv.cout halves per pixel, at 1 / (2 · reduce) of the image.
  virtual cudaError_t run(cudaStream_t stream, const Inputs& in, int height, int width, void* out) const = 0;
};

}  // namespace kirari::gpu::cuda::rife
