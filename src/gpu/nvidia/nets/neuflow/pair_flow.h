// NeuFlow v2 at the boundary of GMFlow in the GMFSS pair.
#pragma once

#include <cuda_runtime_api.h>
#include <expected>
#include <memory>

#include "core/types.h"
#include "gpu/nvidia/nets/gmflow/pair_flow_net.h"
#include "onnx/gmflow_onnx_view.h"

namespace kirari::gpu::cuda {

// For a pair whose motion comes from NeuFlow (onnx/neuflow_native.h). height × width: the fusion's size. The
// weights go through stream.
std::expected<std::unique_ptr<GmflowPairFlowNet>, Refusal> neuflow_pair_flow(const onnx::OnnxView& pair,
                                                                             int height, int width,
                                                                             cudaStream_t stream);

}  // namespace kirari::gpu::cuda
