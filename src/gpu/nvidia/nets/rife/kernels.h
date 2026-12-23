// Sections: End of the network; RIFE v1 kernels.
//
// What the CUDA kernels of RIFE have in common with the host: the end of the fused network
// (kernels/spec/rife_fused.h), which its last layer does (nets/rife/finish.cu), and the kernels on the frames
// themselves. The assembly between the blocks is in nets/rife/glue.h.

#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

#include "gpu/nvidia/nets/rife/tables.h"

// --- End of the network ---

namespace kirari::gpu::cuda {

// The end: the last block's flow added to that of the others, then either the frame (warp of both frames,
// sigmoid mask, blend), or the final flow and the mask (RIFE's motion variant, whose warp the chain redoes).
struct FusedFinishParams {
  int height = 0;
  int width = 0;
  const void* input = nullptr;
  // The flows of the blocks before the last.
  rife::FlowTable flow_before[rife::kFlowTables];  // NOLINT(modernize-avoid-c-arrays): read in a kernel
  void* image = nullptr;                           // 3 planes, or null
  void* flow = nullptr;  // the 4 values of each point (motion variant; warp/motion.cuh, store_flow)
  void* mask = nullptr;  // 1 plane (motion variant)
  int cubic = 0;         // 1: warp of the frame in Catmull-Rom (kernels::RifeWarp), bilinear otherwise
  // The window of the source frame in the filled tensor (kernels::rife_window): the frame's warp is bounded
  // there, without reading the black border. The whole tensor if the caller does not know it.
  int window_left = 0;
  int window_top = 0;
  int window_width = 0;
  int window_height = 0;
};

// The window of p, or the whole tensor if it is empty (the caller does not know it): without this fallback,
// the tap clamped to [0, -1] and read before the plane.
inline FusedFinishParams with_window(FusedFinishParams p) {
  if (p.window_width <= 0 || p.window_height <= 0) {
    p.window_left = 0;
    p.window_top = 0;
    p.window_width = p.width;
    p.window_height = p.height;
  }
  return p;
}

}  // namespace kirari::gpu::cuda

// --- RIFE v1 kernels ---

// CUDA kernels of RIFE, on FP16 RGB frames already ingested at the working size (free, the one the chain
// chooses):
// - the RIFE input (kernels/spec/rife.h): 11 planes padded to a multiple of 64, frame a, frame b, instant t,
//     grids and steps, studio black around the window;
//   - the crop of the padded output to the window;
// - the measurements of a pair (kernels/spec/detect.h) on the luma taken from the RGB: sum of differences for
//     the scene cut, worst 16 × 16 block for held drawings (kernels/spec/detect.h).
// RIFE receives the chain's RGB (matrix of the source) and its output goes as is to SPAN: no YUV round trip,
// both networks see the same space.

namespace kirari::gpu::cuda {

struct RifeInputParams {
  const void* a = nullptr;  // 1 × 3 × height × width, FP16
  const void* b = nullptr;
  int width = 0;  // window of the frame
  int height = 0;
  int padded_width = 0;  // rife_geometry
  int padded_height = 0;
  int left = 0;
  int top = 0;
  float black = 0.0F;     // black in the chain's RGB: always 0, the chain ingests in limited range
  float time = 0.5F;      // instant t, 0 < t < 1
  void* input = nullptr;  // 1 × planes × padded_height × padded_width, FP16
  // 11 for RIFE; 7 for RIFE v2 (frames and instant, without grids); 6: the two frames alone.
  int planes = 11;
  bool mesh = true;  // false: the grid (planes 7 to 10) already written stays as is (rife_pair)
  // True: the edge copies the nearest pixel of the window instead of black (the GMFSS input).
  bool replicate = false;
};

cudaError_t launch_rife_input(const RifeInputParams& params, cudaStream_t stream);

struct RifeCropParams {
  const void* padded = nullptr;  // 1 × 3 × padded_height × padded_width, FP16
  int padded_width = 0;
  int padded_height = 0;
  int left = 0;
  int top = 0;
  int width = 0;
  int height = 0;
  void* out = nullptr;  // 1 × 3 × height × width, FP16
};

cudaError_t launch_rife_crop(const RifeCropParams& params, cudaStream_t stream);

// Measurements of a pair: total = Σ |Ya − Yb| (Y in [0, 1], BT.709 on the RGB), worst = worst 16 × 16 block,
// mean of the differences × levels × 256 truncated (1/256 of an 8-bit level). Both outputs are reset by the
// caller before the launch.
struct PairDiffParams {
  const void* a = nullptr;  // 1 × 3 × height × width, FP16
  const void* b = nullptr;
  int width = 0;
  int height = 0;
  float levels = 219.0F;  // 8-bit luma steps between black and white: 219 limited, 255 full
  // Luma coefficients of the source's matrix (kernels/spec/color.h): the measured luma is that of the stream
  // (kernels/spec/detect.h), BT.601 for a DVD, not always BT.709.
  float kr = 0.2126F;
  float kb = 0.0722F;
  double* total = nullptr;
  unsigned int* worst = nullptr;
  unsigned int* blocks = nullptr;  // the difference of each block, row by row, like worst; null: not written
  // KIRARI_AB_ORDERED_REDUCTIONS: the sum of each block, row by row, then added in a fixed order
  // (io/ordered_sum.cuh); null: total through atomicAdd, in block order.
  float* partials = nullptr;
};

cudaError_t launch_pair_diff(const PairDiffParams& params, cudaStream_t stream);

}  // namespace kirari::gpu::cuda
