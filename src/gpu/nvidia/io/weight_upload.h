// A resampling table (kernels/ref/resample.h) on the device: the chroma's, for the ingestion and the YUV
// export.
#pragma once

#include <cuda_runtime_api.h>
#include <expected>

#include "core/types.h"
#include "kernels/ref/resample.h"

namespace kirari::gpu::cuda {

// The start of each output and the weights, in a row. In the pool, on the lane's stream: neither cudaMalloc
// nor cudaMemcpy, which wait for the whole device. The stream is waited for before returning (once per size
// change): the host tables may die on return.
std::expected<void, Refusal> upload_weights(const kernels::ref::Weights& table, int*& start, float*& weights,
                                            cudaStream_t stream);

}  // namespace kirari::gpu::cuda
