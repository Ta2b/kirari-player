// The inputs of TemporalFix's blocks (kernels/spec/tfix_fused.h, docs/temporalfix.md), host side. The frames
// of the window go through a table in device memory (nets/tfix/window.h), written by the engine before each
// window: the captured CUDA graph thus does not depend on the buffers the window chooses, which rotate from
// one frame to the next.
#pragma once

#include <array>
#include <cstddef>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include "gpu/nvidia/nets/tfix/window.h"
#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::cuda {

// For each block, whether its first convolution makes its input by itself (tfix_glue_conv.h): the buffer of
// this input then holds nothing but the flow it was given, which the next block reads.
using TfixGlued = std::array<bool, kernels::kTfixLevels>;

// What the kernels of the blocks know: the sizes, and the buffers of the six supports, one after the other,
// all in FP16 with the channels of a point side by side. C arrays: read as they are by the kernels.
// NOLINTBEGIN(modernize-avoid-c-arrays)
struct TfixShape {
  int lh[kernels::kTfixLevels] = {};  // the inputs of the blocks (tfix_level)
  int lw[kernels::kTfixLevels] = {};
  int yh[kernels::kTfixLevels] = {};  // their outputs (tfix_block_y)
  int yw[kernels::kTfixLevels] = {};
  __half* x[kernels::kTfixLevels] = {};  // of tfix_in_ld channels per point
  __half* y[kernels::kTfixLevels] = {};  // of kOut
  // The flow that a block was given, two channels, and the channels from a point to the next: in its input,
  // or alone.
  __half* flow[kernels::kTfixLevels] = {};
  int flow_ld[kernels::kTfixLevels] = {};
  __half* confidence = nullptr;  // a plane per support, of the size of the last input
  const tfix::Table* table = nullptr;
  static constexpr int kOut = tfix::LastFlow::kPoint / 2;

  // What the end of the window reads of the last block.
  tfix::LastFlow last_flow() const;
};
// NOLINTEND(modernize-avoid-c-arrays)

// The buffers of a window of height × width of the network, from `zone` on (aligned to 256 bytes), and how
// many bytes they take, whatever `zone` is.
struct TfixZone {
  TfixShape shape;
  tfix::Table* table = nullptr;  // where the engine copies it
  std::size_t bytes = 0;
};
TfixZone tfix_zone(int height, int width, const TfixGlued& glued, void* zone);

// X0, the input of block 0.
cudaError_t launch_tfix_first(const TfixShape& shape, cudaStream_t stream);
// X_level (1 or 2) from Y_{level-1} and the flow of block level-1: upscaled flow, displaced supports, Concat.
cudaError_t launch_tfix_glue(const TfixShape& shape, int level, cudaStream_t stream);

}  // namespace kirari::gpu::cuda
