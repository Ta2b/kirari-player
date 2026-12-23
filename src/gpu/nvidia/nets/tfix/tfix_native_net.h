// Native TemporalFix (docs/temporalfix.md): the five convolution pieces of fused TemporalFix
// (onnx/tfix_split.h: the encoder, blocks 0 to 2, the confidence head) through the kernels of
// kernels/conv/conv.cuh. The glue, the warps and the blend are those of tfix_fused_kernels.h, which then
// write and read X, Y and the head per pixel (TfixShape::native).
//
// - The encoder reads the three planes of a network frame, and writes its four feature planes at the same
//   size (its last convolution, at half resolution, upscaled ×2 in half-pixel bilinear: the graph's Resize);
// - a block or the head reads the six supports as one batch (blockIdx.z), with pitch kernels::tfix_in_ld, and
//   writes with pitch kernels::tfix_out_ld.
// Header without std::expected: it is read by nvcc in C++20.
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>
#include <vector>

#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/conv/sums.h"
#include "gpu/nvidia/nets/tfix/tfix_fused_kernels.h"

namespace kirari::gpu::cuda {

class TfixNativeNet {
 public:
  virtual ~TfixNativeNet() = default;
  // pieces: the encoder, blocks 0 to 2 and the head (layers of onnx::rife_native_layers, without transposed);
  // height × width: the network (even, kernels::tfix_size_valid). sums: f16, mixed or f32. compact_head: the
  // head's input with pitch 24 when the head is fused with f16 sums (head_in_ld); false, the convolutions'
  // pitch of 32, the reference of the parity tests. Nothing, and error filled, if a layer goes beyond what
  // the kernels do, or if the weights do not upload.
  static std::unique_ptr<TfixNativeNet> create(const std::vector<RifeNativePiece>& pieces, int height,
                                               int width, ConvSums sums, std::string& error,
                                               bool compact_head = true);
  // The work area (activations between the layers, partial sums): bytes, of the encoder alone, and of all the
  // pieces (the largest).
  virtual std::int64_t encoder_workspace_bytes() const = 0;
  virtual std::int64_t workspace_bytes() const = 0;
  // The encoder on a frame (3 planes height × width) to features (4 planes height × width).
  virtual cudaError_t encode(cudaStream_t stream, const void* image, void* traits, void* workspace) const = 0;
  // Piece k of the window (0 to 2: the blocks; 3: the head), on the six supports: x to y.
  virtual cudaError_t window(cudaStream_t stream, int k, const void* x, void* y, void* workspace) const = 0;
  // Block k (1 or 2) glue included (tfix_glue_conv.h), if its first layer has that shape: X_k is no longer
  // written by the glue, except its flow.
  virtual bool glues(int k) const = 0;
  virtual cudaError_t window_glued(cudaStream_t stream, int k, const TfixShape& shape, void* y,
                                   void* workspace) const = 0;
  virtual ConvSums sums() const = 0;
  // The pitch of the head input that the head reads: 24 when the head is fused with f16 sums (the time
  // channel and the zeros redone by it), 32 otherwise (kernels::tfix_in_ld).
  virtual int head_in_ld() const = 0;
};

}  // namespace kirari::gpu::cuda
