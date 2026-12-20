// The chain of a native TemporalFix window (docs/temporalfix.md), in launch order: X0, block 0, blocks 1 and
// 2 (their glue fused into the first layer or launched apart), the head's input, the head, the blend.
// TfixWindowEngine captures it in its graph; the tests run it on their own zones. Header without
// std::expected: nvcc reads it in C++20.
#pragma once

#include <cuda_runtime_api.h>

#include "gpu/nvidia/nets/tfix/tfix_fused_kernels.h"
#include "gpu/nvidia/nets/tfix/tfix_native_net.h"

namespace kirari::gpu::cuda {

// The compact window that the net's plan allows (kernels::TfixCompact): the zone's layout and its TfixShape
// follow it.
kernels::TfixCompact tfix_window_compact(const TfixNativeNet& net);

// The window on the zone shape describes (tfix_shape with tfix_window_compact(net)); workspace: the net's
// work zone (workspace_bytes). cudaErrorInvalidValue if the shape does not follow the net's plan: the head
// would read its input at another stride than conf_kernel writes it.
cudaError_t run_tfix_window(const TfixNativeNet& net, const TfixShape& shape, void* workspace,
                            cudaStream_t stream);

}  // namespace kirari::gpu::cuda
