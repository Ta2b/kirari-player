// The upload of a resampling table (weight_upload.h).
#include "gpu/nvidia/io/weight_upload.h"

#include <cstddef>

#include "gpu/nvidia/cuda_status.h"
#include "gpu/nvidia/cuda_warn.h"
#include "gpu/nvidia/sched/pool.h"

namespace kirari::gpu::cuda {

std::expected<void, Refusal> upload_weights(const kernels::ref::Weights& table, int*& start, float*& weights,
                                            cudaStream_t stream) {
  const std::size_t starts = table.start.size() * sizeof(int);
  const std::size_t taps = table.w.size() * sizeof(float);
  if (auto ok = pool_malloc(start, starts, stream); !ok) return ok;
  if (auto ok = pool_malloc(weights, taps, stream); !ok) return ok;
  if (auto ok = cuda_check(cudaMemcpyAsync(start, table.start.data(), starts, cudaMemcpyHostToDevice, stream),
                           "cudaMemcpyAsync");
      !ok)
    return ok;
  if (auto ok = cuda_check(cudaMemcpyAsync(weights, table.w.data(), taps, cudaMemcpyHostToDevice, stream),
                           "cudaMemcpyAsync");
      !ok)
    return ok;
  return cuda_check(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
}

}  // namespace kirari::gpu::cuda
