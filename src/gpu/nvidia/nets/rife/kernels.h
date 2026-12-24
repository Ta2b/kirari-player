// CUDA kernels of RIFE, on FP16 RGB frames already ingested at the working size (free, the one the chain
// chooses):
// - the RIFE input (kernels/spec/rife.h): 11 planes padded to a multiple of kRifeAlign, frame a, frame b,
//     instant t, grids and steps, studio black around the window;
//   - the crop of the padded output to the window;
// - the measurements of a pair (kernels/spec/detect.h) on the luma taken from the RGB: sum of differences for
//     the scene cut, worst 16 × 16 block for held drawings (kernels/spec/detect.h).
// RIFE receives the chain's RGB (matrix of the source) and its output goes as is to SPAN: no YUV round trip,
// both networks see the same space.
#pragma once

#include <cuda_runtime_api.h>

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
