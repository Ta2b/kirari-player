// The fused TemporalFix kernels (kernels/spec/tfix_fused.h), host side. All read and write FP16 stored in
// planes, and compute in FP32. The window's frames go through an address table in device memory (TfixTable),
// set by the engine before each window: the captured CUDA graph thus does not depend on the buffers the
// window chooses, which rotate from one frame to the next.
#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>

#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::cuda {

// The addresses of a window: the seven frames at the working size (rgb) and their kept buffers (packed,
// kernels::TfixPacked), in window order; the output at the working size. C arrays: read as they are by the
// kernels.
struct TfixTable {
  const void* rgb[kernels::kTfixFrames] = {};     // NOLINT(modernize-avoid-c-arrays)
  const void* packed[kernels::kTfixFrames] = {};  // NOLINT(modernize-avoid-c-arrays)
  void* out = nullptr;
};
static_assert(sizeof(TfixTable) <= 256);

// What all the window's kernels know: the network's size, the half size, the layout of the kept buffers and
// of the area. The offsets of kernels::TfixPacked and kernels::TfixLayout copied into C arrays (device code
// does not call the host's constexpr functions): tfix_shape fills them.
struct TfixShape {
  int height = 0;  // the network (half the working size at half size)
  int width = 0;
  bool half = false;
  int lh[kernels::kTfixLevels] = {};  // NOLINT(modernize-avoid-c-arrays) the levels (tfix_level)
  int lw[kernels::kTfixLevels] = {};  // NOLINT(modernize-avoid-c-arrays)
  int yh[kernels::kTfixLevels] = {};  // NOLINT(modernize-avoid-c-arrays) Y_b (tfix_block_y)
  int yw[kernels::kTfixLevels] = {};  // NOLINT(modernize-avoid-c-arrays)
  std::size_t image = 0;              // TfixPacked
  std::size_t traits = 0;
  std::size_t pyramid[kernels::kTfixLevels] = {};  // NOLINT(modernize-avoid-c-arrays)
  std::size_t x[kernels::kTfixLevels] = {};        // NOLINT(modernize-avoid-c-arrays) TfixLayout
  std::size_t y[kernels::kTfixLevels] = {};        // NOLINT(modernize-avoid-c-arrays)
  std::size_t conf_in = 0;
  std::size_t mask_half = 0;
  std::size_t conf_out = 0;
  std::size_t net_out = 0;
  // The layout of X_b, Y_b, and of the input and output of the head: in planes (the old one), or per pixel
  // with pitch *_ld (native kernels, kernels::tfix_in_ld and tfix_out_ld). In planes, the pitch is the number
  // of channels.
  bool native = false;
  int xld[kernels::kTfixLevels] = {};  // NOLINT(modernize-avoid-c-arrays)
  int yld = 0;
  int conf_ld = 0;  // kTfixHeadCompactLd with flow_compact: the fused head redoes the time and the padding
  int conf_out_ld = 0;
  // Fused level-2 glue and head (per pixel), the default: X2's flow stored alone at the start of its place,
  // two channels per point (tfix::level2_flow), and conf_ld of kTfixHeadCompactLd.
  bool flow_compact = false;
  // Fused level-1 glue: X1's flow stored alone at the start of its place, two channels per point
  // (tfix::level1_flow).
  bool flow1_compact = false;
  void* zone = nullptr;              // the start of the window's buffers (TfixLayout)
  const TfixTable* table = nullptr;  // in the area (TfixLayout::table)
};

// compact: the compact native window (kernels::TfixCompact), whose layout the zone follows.
TfixShape tfix_shape(int height, int width, bool half, void* zone, bool native,
                     kernels::TfixCompact compact = {});

// The fused encoder, before the encoder engine (half size): the working frame (3 planes, 2H × 2W) averaged 2
// × 2 into packed (TfixPacked::image).
cudaError_t launch_tfix_pool(const void* rgb, void* packed, int height, int width, cudaStream_t stream);

// The fused encoder, after the encoder engine: the three pyramid levels of the frame (image, or
// TfixPacked::image at half size) and of its features (TfixPacked::traits), into packed.
cudaError_t launch_tfix_pyramid(const void* image, void* packed, int height, int width, bool half,
                                cudaStream_t stream);

// X0, the input of block 0.
cudaError_t launch_tfix_first(const TfixShape& shape, cudaStream_t stream);
// X_level (1 or 2) from Y_{level-1} and X_{level-1}: upscaled flow, displaced supports, Concat.
cudaError_t launch_tfix_glue(const TfixShape& shape, int level, cudaStream_t stream);
// The input of the confidence head and the averaged mask, from Y2 and X2: full-size flow, displaced supports,
// their blur reduced to half resolution.
cudaError_t launch_tfix_conf(const TfixShape& shape, cudaStream_t stream);
// The final blend from the head's output: the output (table->out), or at half size the network's output then
// its transfer onto the whole frame.
cudaError_t launch_tfix_blend(const TfixShape& shape, cudaStream_t stream);

}  // namespace kirari::gpu::cuda
