// Fused RIFE (kernels/spec/rife_fused.h) as an engine that interpolates (nets/rife/interpolation.h). The
// encoder (nets/rife/encoder.h), then for each block the assembly of its input with its first convolution
// (nets/rife/glue.h), then the rest of its layers with what the blocks after it need of them, or the motion
// (nets/rife/trunk.h). The interface is that of the whole RIFE engine: an input 1 × 11 × H × W (rife_input);
// the image goes through its own warp (nets/rife/image.h).
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <expected>
#include <memory>
#include <vector>

#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/nets/rife/encoder.h"
#include "gpu/nvidia/nets/rife/frames.h"
#include "gpu/nvidia/nets/rife/glue.h"
#include "gpu/nvidia/nets/rife/interpolation.h"
#include "gpu/nvidia/nets/rife/trunk.h"
#include "gpu/nvidia/verdict/keys.h"
#include "kernels/spec/rife_fused.h"
#include "kernels/spec/warp.h"

namespace kirari::gpu::cuda {

class RifeFusedEngine final : public InterpolationEngine {
 public:
  // Loads the pieces, the encoder then the blocks, and tries the chain in shared. Refusal: a split or layers
  // the kernels do not take, memory, CUDA error of the trial.
  static std::expected<std::unique_ptr<RifeFusedEngine>, Refusal> load(
      const RifeFusedKey& key, const std::vector<RifeNativePiece>& pieces,
      const std::shared_ptr<SharedActivations>& shared);

  // The window of the source frame in the filled tensor (kernels::rife_window), which the backend knows
  // through rife_input: the warp of the image does not go outside it. Outside the tensor: the tensor.
  void set_window(const kernels::Window& window);

 private:
  struct Block {
    std::unique_ptr<rife::Glue> glue;
    rife::Trunk trunk;
  };
  explicit RifeFusedEngine(const RifeFusedKey& key);
  // The parts of the network, their weights through loading. Empty, or why they are refused.
  std::expected<void, Refusal> build(const std::vector<RifeNativePiece>& pieces, cudaStream_t loading);
  std::expected<void, Refusal> add_block(const RifeNativePiece& piece, cudaStream_t loading);

  std::expected<void, Refusal> chain(cudaStream_t stream, const Call& call) const override;
  std::uintptr_t variant() const override;  // the window

  kernels::RifeFusedPlan plan_;
  kernels::RifeWarp warp_;
  kernels::Window window_;  // set_window
  std::unique_ptr<rife::Frames> frames_;
  std::unique_ptr<rife::Encoder> encoder_;
  std::vector<Block> blocks_;
};

}  // namespace kirari::gpu::cuda
