// The launch's side of kernels/discard.h.
#pragma once

#include <cstdint>

#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/kernels/discard.h"

namespace kirari::gpu::cuda {

// The two versions of a kernel, with its discards and without any: the launches that had none, and only
// jumped over them, were 0.3 to 0.4 µs longer (docs/engines.md, "What the L2 keeps").
template <class Kernel>
struct Both {
  Kernel* with = nullptr;
  Kernel* without = nullptr;

  Kernel* of(const Dead& dead) const { return dead.any() ? with : without; }
};
template <class Kernel>
cudaError_t allow_shared(const Both<Kernel>& kernels, int bytes) {
  const cudaError_t error = allow_shared(kernels.with, bytes);
  return error == cudaSuccess ? allow_shared(kernels.without, bytes) : error;
}

// Every warp of the launch throws its share away before it starts to work. The launches that read these
// lines are over, and none of this one writes there.
__device__ __forceinline__ void discard(const Dead& dead) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800  // sm_75 does not have the instruction
  const auto each = static_cast<int>(blockDim.x / 32), all = static_cast<int>(gridDim.x * gridDim.y) * each,
             mine = static_cast<int>(blockIdx.y * gridDim.x + blockIdx.x) * each +
                    static_cast<int>(threadIdx.x / 32),
             lane = static_cast<int>(threadIdx.x % 32);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const Dead::Run& run = dead.runs[i];
#pragma unroll 1
    for (int turn = mine; turn < run.rows << run.shift; turn += all) {
      const int row = turn >> run.shift, line = (turn - (row << run.shift)) * 32 + lane;
      if (line >= run.lines) continue;
      const auto from = reinterpret_cast<std::uint64_t>(run.at) + static_cast<unsigned>(row * run.pitch),
                 first = (from + Dead::kLine - 1) / Dead::kLine;  // of the row
      asm volatile("discard.global.L2 [%0], 128;" ::"l"((first + static_cast<unsigned>(line)) * Dead::kLine)
                   : "memory");
    }
  }
#endif
}

}  // namespace kirari::gpu::cuda
