// What follows the assembly in a block of RIFE or of DistilDRBA (docs/engines.md, "Second convolutions and
// heads"): its second convolution (kernels/conv/down.h), its residual layers (kernels/conv/residual.h), and
// its last layer with what the blocks after it need of it, or the motion (nets/rife/head.h).
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <expected>
#include <memory>
#include <string_view>

#include "core/types.h"
#include "gpu/nvidia/kernels/conv/down.h"
#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/conv/residual.h"
#include "gpu/nvidia/kernels/discard.h"
#include "gpu/nvidia/nets/rife/head.h"
#include "gpu/nvidia/nets/rife/tables.h"

namespace kirari::gpu::cuda::rife {

class Trunk {
 public:
  // piece: the layers of the block, the first of which is the assembly's. height × width: after the first
  // two. The weights go through loading. name: of the block, for the refusals.
  static std::expected<Trunk, Refusal> create(std::string_view name, const RifeNativePiece& piece,
                                              Head::Gives gives, int height, int width, cudaStream_t loading);
  // What its launches write and nobody reads after the block, in bytes.
  std::int64_t written() const { return in_bytes_ + chain_->bytes(); }
  // They throw it away (kernels/discard.h), once asked to.
  void throw_away() { throws_ = true; }
  // in: what the first layer gave, halves by pixel, that nobody reads after the block; dead: what the first
  // layer was the last one to read.
  std::expected<void, Refusal> run(cudaStream_t stream, void* in, const Dead& dead, const Tables& tables,
                                   const Motion& motion) const;
  // What the block leaves for the launch after it to throw away.
  Dead spent() const { return asked(chain_->spent()); }

 private:
  Trunk() = default;
  Dead asked(const Dead& dead) const { return throws_ ? dead : Dead{}; }

  bool throws_ = false;
  std::int64_t in_bytes_ = 0;
  std::unique_ptr<Down> down_;
  std::unique_ptr<residual::Chain> chain_;
  std::unique_ptr<Head> head_;
};

}  // namespace kirari::gpu::cuda::rife
