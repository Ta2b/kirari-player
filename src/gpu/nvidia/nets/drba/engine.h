// Fused DistilDRBA (kernels/spec/drba_fused.h) as an engine that interpolates (nets/rife/interpolation.h).
// The encoder of RIFE, on images reduced first (nets/rife/encoder.h), then for each of the three blocks the
// assembly of its input with its first convolution (nets/drba/glue.h), whose half does not depend on the
// instant, and the rest of its layers (nets/rife/trunk.h), then the motion enlarged to the size of the images
// (nets/drba/end.h). The interface is that of the whole DistilDRBA engine: two inputs "pair01" and "pair12"
// of 1 × 7 × H × W (rife_input), three images in the order of time; the image goes through its own warp
// (nets/rife/image.h).
#pragma once

#include <cuda_runtime_api.h>
#include <expected>
#include <memory>
#include <span>
#include <vector>

#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/nets/drba/frames.h"
#include "gpu/nvidia/nets/drba/glue.h"
#include "gpu/nvidia/nets/rife/encoder.h"
#include "gpu/nvidia/nets/rife/interpolation.h"
#include "gpu/nvidia/nets/rife/trunk.h"
#include "gpu/nvidia/verdict/keys.h"
#include "kernels/spec/drba_fused.h"

namespace kirari::gpu::cuda {

class DrbaFusedEngine final : public InterpolationEngine {
 public:
  // Loads the pieces, the encoder then the blocks, and tries the chain in shared. Refusal: a split or layers
  // the kernels do not take, memory, CUDA error of the trial.
  static std::expected<std::unique_ptr<DrbaFusedEngine>, Refusal> load(
      const DrbaFusedKey& key, std::span<const RifeNativePiece> pieces,
      const std::shared_ptr<SharedActivations>& shared);

 private:
  struct Block {
    std::unique_ptr<drba::Glue> glue;
    rife::Trunk trunk;
  };
  explicit DrbaFusedEngine(const DrbaFusedKey& key);
  // The parts of the network, their weights through loading. Empty, or why they are refused.
  std::expected<void, Refusal> build(std::span<const RifeNativePiece> pieces, cudaStream_t loading);

  std::expected<void, Refusal> chain(cudaStream_t stream, const Call& call) const override;

  kernels::DrbaFusedPlan plan_;
  std::unique_ptr<drba::Frames> frames_;
  std::unique_ptr<rife::Encoder> encoder_;
  std::vector<Block> blocks_;
};

}  // namespace kirari::gpu::cuda
