// The first convolution of a native TemporalFix block (levels 1 and 2), glue included (tfix_glue_conv.cu).
// Read by nvcc only (C++20).
#pragma once

#include <cuda_runtime_api.h>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/kernels/conv/sums.h"
#include "gpu/nvidia/nets/tfix/tfix_fused_kernels.h"

namespace kirari::gpu::cuda {

// A 3 × 3 convolution with stride 2, 32 input channels in one slice, without K split or residual: that of
// conv_native::conv_kernel (batch, NHWC output), but its input tile is X_level computed by tfix::glue_point
// instead of being read; p.in is not read. The flow (channels 24 and 25 of X_level), which the next level's
// glue and the head read, is written into X_level, or apart at level 2 (tfix::level2_flow).
using TfixGlueConvLaunch = void (*)(dim3 grid, int smem, cudaStream_t stream,
                                    const conv_native::BatchParams& p, const TfixShape& shape, int level);
// The kernel of these sums and of this output tile (16, 32, or 64 in f16); null otherwise.
TfixGlueConvLaunch pick_tfix_glue_conv(ConvSums sums, int ct);

}  // namespace kirari::gpu::cuda
