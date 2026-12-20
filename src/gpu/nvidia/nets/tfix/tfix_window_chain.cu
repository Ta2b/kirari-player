// The chain of a native TemporalFix window (tfix_window_chain.h).
#include <cstddef>

#include "gpu/nvidia/nets/tfix/tfix_plan.h"
#include "gpu/nvidia/nets/tfix/tfix_window_chain.h"

namespace kirari::gpu::cuda {
namespace {

void* at(const TfixShape& shape, std::size_t elements) {
  return static_cast<std::byte*>(shape.zone) + elements * 2U;
}

}  // namespace

kernels::TfixCompact tfix_window_compact(const TfixNativeNet& net) {
  return tfix_plan::compact_of(net.glues(1), net.head_in_ld());
}

cudaError_t run_tfix_window(const TfixNativeNet& net, const TfixShape& shape, void* workspace,
                            cudaStream_t stream) {
  const kernels::TfixCompact compact = tfix_window_compact(net);
  if (!shape.native || shape.conf_ld != net.head_in_ld() || shape.flow_compact != compact.flow2 ||
      shape.flow1_compact != compact.flow1)
    return cudaErrorInvalidValue;
  if (cudaError_t e = launch_tfix_first(shape, stream); e != cudaSuccess) return e;
  if (cudaError_t e = net.window(stream, 0, at(shape, shape.x[0]), at(shape, shape.y[0]), workspace);
      e != cudaSuccess)
    return e;
  for (int level = 1; level < kernels::kTfixLevels; ++level) {
    void* const y = at(shape, shape.y[level]);
    if (net.glues(level)) {
      if (cudaError_t e = net.window_glued(stream, level, shape, y, workspace); e != cudaSuccess) return e;
      continue;
    }
    if (cudaError_t e = launch_tfix_glue(shape, level, stream); e != cudaSuccess) return e;
    if (cudaError_t e = net.window(stream, level, at(shape, shape.x[level]), y, workspace); e != cudaSuccess)
      return e;
  }
  if (cudaError_t e = launch_tfix_conf(shape, stream); e != cudaSuccess) return e;
  if (cudaError_t e = net.window(stream, kernels::kTfixLevels, at(shape, shape.conf_in),
                                 at(shape, shape.conf_out), workspace);
      e != cudaSuccess)
    return e;
  return launch_tfix_blend(shape, stream);
}

}  // namespace kirari::gpu::cuda
