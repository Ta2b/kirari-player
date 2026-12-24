// The convolutions of TemporalFix (docs/temporalfix.md) but those of its confidence: the encoder's, or those
// of blocks 0 to 2 (onnx/tfix_split.h), through the kernels of kernels/conv/conv.cuh.
// Header without std::expected: it is read by nvcc in C++20.
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <span>
#include <string>

#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/conv/sums.h"
#include "gpu/nvidia/nets/tfix/tfix_fused_kernels.h"

namespace kirari::gpu::cuda {

class TfixNativeNet {
 public:
  virtual ~TfixNativeNet() = default;
  // The layers of onnx::rife_native_layers, without transposed: of the encoder up to its last convolution, or
  // of each block. height × width: the network (kernels::tfix_size_valid). Nothing, and error filled, if a
  // layer goes beyond what the kernels do, or if the weights do not upload.
  static std::unique_ptr<TfixNativeNet> encoder(const RifeNativePiece& piece, int height, int width,
                                                ConvSums sums, std::string& error);
  static std::unique_ptr<TfixNativeNet> blocks(std::span<const RifeNativePiece> pieces, int height, int width,
                                               ConvSums sums, std::string& error);
  // The work area (activations between the layers, partial sums, what the encoder returns).
  virtual std::int64_t workspace_bytes() const = 0;
  // An image, three planes height × width: `encoded`, in the workspace, half as large, tfix::kEncoded halves
  // per point.
  virtual cudaError_t encode(cudaStream_t stream, const void* image, void* workspace,
                             const void*& encoded) const = 0;
  // Block b on the six supports, one batch: from the frames and the output of the block before it to its own.
  virtual cudaError_t block(cudaStream_t stream, int b, const TfixShape& shape, void* workspace) const = 0;
  // The blocks whose first convolution makes their input: the places of a window follow (tfix_zone).
  virtual TfixGlued glued() const = 0;
};

}  // namespace kirari::gpu::cuda
