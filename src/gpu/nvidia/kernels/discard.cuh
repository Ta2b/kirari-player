// The launch's side of kernels/discard.h.
#pragma once

#include "gpu/nvidia/kernels/discard.h"

namespace kirari::gpu::cuda {

// Every thread of the launch throws its share away before it starts to work. The launches that read these
// lines are over, and none of this one writes there.
__device__ __forceinline__ void discard(const Dead& dead) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800  // sm_75 does not have the instruction
  const auto all = static_cast<int>(gridDim.x * blockDim.x),
             mine = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll 1
    for (int line = mine; line < dead.runs[i].lines; line += all)
      asm volatile(
          "discard.global.L2 [%0], 128;" ::"l"(dead.runs[i].at + static_cast<long>(line) * Dead::kLine)
          : "memory");
#endif
}

}  // namespace kirari::gpu::cuda
