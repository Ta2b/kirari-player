// The integer SPAN in FP16, through direct convolutions written separately from the network's kernels
// (nets/span/net.h): one output per thread, f32 sums in filter order, each tensor rounded to FP16 as the
// network stores it. The parity reference of the native FP16 SPAN (node_parity.h) and of the --reference mode
// of kirari_span_fp8_run. Slow: a checking tool, not a player path. Without std::expected or <format>: nvcc
// does not read them.
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>

#include "gpu/nvidia/nets/span/net.h"

namespace kirari::gpu::cuda {

class SpanFp8Reference {
 public:
  // Uploads the weights (FP16) and reserves the work area for height × width frames, already judged by
  // span_fp8::size_refusal. Null if the upload fails.
  static std::unique_ptr<SpanFp8Reference> create(const SpanFp8Weights& weights, int height, int width,
                                                  SpanFp8Status& status, std::string& error);
  ~SpanFp8Reference();
  SpanFp8Reference(const SpanFp8Reference&) = delete;
  SpanFp8Reference& operator=(const SpanFp8Reference&) = delete;

  // Passes one frame: input 3×H×W FP16 NCHW, output 3×2H×2W FP16 (device addresses). Synchronous on stream.
  // False if a launch fails, with the reason in error.
  bool run(cudaStream_t stream, const void* input, void* output, std::string& error);

 private:
  struct Impl;
  explicit SpanFp8Reference(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace kirari::gpu::cuda
