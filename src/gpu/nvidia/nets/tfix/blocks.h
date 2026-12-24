// The three blocks of TemporalFix on CUDA (docs/temporalfix.md), each for the six supports of a window: its
// input and its first convolution in one launch (nets/tfix/assembly.h), its second one (kernels/conv/down.h),
// its residual layers, dense in block 0 (kernels/conv/residual.h), separable in the two others
// (kernels/conv/separable.h), and its last convolution (kernels/conv/plain.h). A block with separable layers
// takes the supports by turns (nets/tfix/bands.h).
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <expected>
#include <memory>
#include <span>
#include <vector>

#include "core/types.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/kernels/conv/down.h"
#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/conv/plain.h"
#include "gpu/nvidia/kernels/conv/residual.h"
#include "gpu/nvidia/kernels/conv/separable.h"
#include "gpu/nvidia/nets/tfix/assembly.h"
#include "gpu/nvidia/nets/tfix/window.h"

namespace kirari::gpu::cuda::tfix {

class Blocks {
 public:
  Blocks() = default;  // none
  // pieces: the layers of each block. height × width: of the network. The weights go through stream.
  static std::expected<Blocks, Refusal> create(std::span<const RifeNativePiece> pieces, int height, int width,
                                               const Card& card, cudaStream_t stream);
  std::int64_t workspace_bytes() const { return workspace_; }
  // A block, 0 to 2: from the frames of the table, the middle one laid out (launch_centre), and from what the
  // block before returned, to what this one returns.
  std::expected<void, Refusal> run(cudaStream_t stream, int block, const Places& places,
                                   void* workspace) const;

 private:
  struct Block {
    std::unique_ptr<Assembly> first;
    std::unique_ptr<Down> second;
    // The residual layers are of one kind or the other.
    std::unique_ptr<residual::Chain> dense;
    std::vector<std::unique_ptr<Separable>> separable;
    std::unique_ptr<Plain> last;
    int supports = 0;                               // of a turn
    std::int64_t first_bytes = 0, layer_bytes = 0;  // of what the first one leaves, then each separable one
    bool throws = false;                            // what nobody reads any more (kernels/discard.h)

    cudaError_t run(cudaStream_t stream, const Places& places, const BlockFlow& own, void* workspace) const;
  };
  std::vector<Block> blocks_;
  std::int64_t workspace_ = 0;
};

}  // namespace kirari::gpu::cuda::tfix
