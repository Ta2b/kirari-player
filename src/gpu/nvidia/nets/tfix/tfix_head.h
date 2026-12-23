// The fused confidence head of native TemporalFix (tfix_head.cu, docs/temporalfix.md): its three convolutions
// (25 → 32 and 32 → 32 with activation, then 32 → 1) by tiles, without writing or reading back its two middle
// activations. Header without std::expected: it is read by nvcc in C++20.
#pragma once

#include <cuda_runtime_api.h>
#include <memory>
#include <string>

#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/conv/sums.h"

namespace kirari::gpu::cuda {

class TfixHead {
 public:
  virtual ~TfixHead() = default;
  // head: the three convolutions of the head (onnx::rife_native_layers). Nothing, and error filled, if they
  // are not of this shape (another head then goes layer by layer) or if the weights do not upload.
  static std::unique_ptr<TfixHead> create(const RifeNativePiece& head, ConvSums sums, std::string& error);
  // in: the head input of the six supports (h × w with pitch in_ld: 32, or 24 with f16 sums, without the time
  // or the padding); out: its output (h × w with pitch 8, the channel then seven zeros).
  virtual cudaError_t run(cudaStream_t stream, const void* in, void* out, int h, int w, int batch,
                          int in_ld) const = 0;
};

}  // namespace kirari::gpu::cuda
