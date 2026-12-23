// The end of DistilDRBA on CUDA: the flow and the mask of its last block, at the size of the encoding,
// enlarged to that of the images (docs/engines.md, "DistilDRBA"). C++20: read by nvcc too.
#pragma once

#include <cuda_runtime_api.h>

#include "gpu/nvidia/nets/rife/head.h"
#include "gpu/nvidia/nets/rife/tables.h"

namespace kirari::gpu::cuda::drba {

struct EndParams {
  rife::FlowTable flow;        // in pixels of the table
  const void* mask = nullptr;  // before its sigmoid
  int scale = 4;               // from the tables to the images: 4 or 8
  rife::Motion motion;
};
cudaError_t launch_end(const EndParams& params, cudaStream_t stream);

}  // namespace kirari::gpu::cuda::drba
