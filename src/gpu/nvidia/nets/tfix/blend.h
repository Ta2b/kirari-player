// The end of a TemporalFix window on CUDA (docs/temporalfix.md): the middle frame, corrected by the supports
// that the flow of the last block brings onto it, each as much as the head trusts it. At half size, the
// network's correction is enlarged onto the whole image. C++20: read by nvcc too.
#pragma once

#include <cuda_runtime_api.h>

#include "gpu/nvidia/kernels/discard.h"
#include "gpu/nvidia/nets/tfix/window.h"

namespace kirari::gpu::cuda::tfix {

// The image goes from Table::rgb to Table::out, three planes in FP16. half: twice as large, on each side, as
// the network's image, itself twice as large as the flow.
struct BlendParams {
  const Table* table = nullptr;
  BlockFlow flow;
  const void* confidence = nullptr;  // Places
  bool half = false;
  int first = 0, strips = 0;  // Band::blend_first, Band::blend_strips, which may be zero
  Dead dead;                  // what the launches before have finished with
};
// blocks: one for each multiprocessor of the card.
cudaError_t launch_blend(const BlendParams& params, int blocks, cudaStream_t stream);

}  // namespace kirari::gpu::cuda::tfix
