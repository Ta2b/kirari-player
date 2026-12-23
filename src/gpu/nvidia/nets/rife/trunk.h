// What follows the assembly in a block of RIFE or of DistilDRBA (docs/engines.md, "Second convolutions and
// heads"): its second convolution (kernels/conv/down.h), its residual layers (kernels/conv/residual.h), and
// its last layer with what the blocks after it need of it, or the motion (nets/rife/head.h).
#pragma once

#include <cuda_runtime_api.h>
#include <expected>
#include <memory>
#include <string_view>

#include "core/types.h"
#include "gpu/nvidia/kernels/conv/down.h"
#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/conv/residual.h"
#include "gpu/nvidia/nets/rife/head.h"
#include "gpu/nvidia/nets/rife/tables.h"

namespace kirari::gpu::cuda::rife {

// The refusal of a part of a network that was not made: no kernel takes its layers (cudaErrorInvalidValue),
// or CUDA refused.
std::unexpected<Refusal> not_made(cudaError_t error, std::string_view part);

class Trunk {
 public:
  // piece: the layers of the block, the first of which is the assembly's. height × width: after the first
  // two. The weights go through loading. name: of the block, for the refusals.
  static std::expected<Trunk, Refusal> create(std::string_view name, const RifeNativePiece& piece,
                                              Head::Gives gives, int height, int width, cudaStream_t loading);
  // in: what the first layer gave, halves by pixel.
  std::expected<void, Refusal> run(cudaStream_t stream, const void* in, const Tables& tables,
                                   const Motion& motion) const;

 private:
  Trunk() = default;
  std::unique_ptr<Down> down_;
  std::unique_ptr<residual::Chain> chain_;
  std::unique_ptr<Head> head_;
};

}  // namespace kirari::gpu::cuda::rife
