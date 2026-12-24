// The end of a block of RIFE, of DistilDRBA or of GMFSS's IFNet (docs/cuda-kernels.md, "Second convolutions
// and heads"): its last layer, a transposed 4 × 4 of stride 2, and what the blocks after it need of its
// outputs, in one launch. The outputs themselves are never written. C++20: read by nvcc too.
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>

#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/conv/residual.h"
#include "gpu/nvidia/kernels/discard.h"
#include "gpu/nvidia/nets/rife/tables.h"

namespace kirari::gpu::cuda::rife {

// The motion of the pair at the instant, at the size of the images: the flow as warp/motion.cuh stores it,
// the mask after its sigmoid, in halves.
struct Motion {
  void* flow = nullptr;
  void* mask = nullptr;
};

class Head {
 public:
  enum class Gives : std::uint8_t {
    kTables,  // its flow, its mask and its features (tables.h)
    kAdded,   // the same, its flow added to that of the block before, of the same reduction
    kFlow,    // its flow and its mask: the last block of DistilDRBA, all those of the IFNet
    kMotion,  // the last block of RIFE: the flow of all of them, and the mask
  };
  virtual ~Head() = default;
  // layer: from 64, 96, 128 or 192 channels to 52, or from 32 for the last block; with kFlow, to 20 or more,
  // of which the first 20 are made. height × width: those of its input, the output of the chain. The weights
  // go through stream. Null on a CUDA error, or cudaErrorInvalidValue if no kernel does it.
  static std::unique_ptr<Head> create(const RifeNativeConv& layer, Gives gives, int height, int width,
                                      cudaStream_t stream, cudaError_t& error);
  // dead: what nobody reads any more; tables: those of the network, where the head writes in the one of its
  // size, or reads if it is the last; motion: where the last one writes.
  virtual cudaError_t run(cudaStream_t stream, const residual::Chain& in, const Dead& dead,
                          const Tables& tables, const Motion& motion) const = 0;
};

}  // namespace kirari::gpu::cuda::rife
