#pragma once
// What GMFlow's projections and matchings share (propagation_net.cu, local_kernels.cu and, on an RTX 20,
// global_kernels.cu): their tiles of tokens in shared memory, on the fragments of kernels/conv/conv.cuh.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"

namespace kirari::gpu::cuda::gmflow_propagation {

namespace cn = conv_native;
using cn::Acc;

inline constexpr int kD = 128;
inline constexpr int kThreads = 128;
inline constexpr int kRows = 64;        // queries of a block, keys of a tile, tokens of a projection's block
inline constexpr int kLds = kD + 8;     // stride of a row in shared memory (without bank conflicts)
inline constexpr int kSteps = kD / 16;  // k step of 16 over the channels
inline constexpr int kPairs = kD / 16;  // pairs of n8 tiles over the channels
inline constexpr float kLog2e = 1.4426950408889634F;

using ptx::cp_async_commit;
using ptx::cp_async_wait;

}  // namespace kirari::gpu::cuda::gmflow_propagation
