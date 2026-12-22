// The output tile of the native convolutions (kernels/conv/conv.cuh), without CUDA: a block of kWarps warps
// covers kTW columns by kWarps · rows rows. The plans that count blocks on the host (nets/tfix/tfix_plan.h)
// read it here; conv.cuh takes the same constants.
#pragma once

namespace kirari::gpu::cuda::conv_tile {

inline constexpr int kWarps = 4;
inline constexpr int kTW = 32;

constexpr int tile_rows(int rows) {
  return kWarps * rows;
}

}  // namespace kirari::gpu::cuda::conv_tile
