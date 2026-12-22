// Sections: Fused RIFE kernels; RIFE v1 kernels.
//
// CUDA kernels of fused RIFE (kernels/spec/rife_fused.h): everything the network does at full resolution
// between its native blocks (nets/rife/net.h). One kernel per block replaces DepthToSpace, Resize ×d, flow
// scaling, accumulation, grid, GridSample, Cast, Split/Reshape/Concat and the input Resize of the next block.
// That Resize (scale 1/d, half-pixel, linear) is an exact mean of 2 × 2 full-resolution pixels (d ≥ 2) or the
// identity (d = 1): the kernels only evaluate the flow and the warp on the pixels the next block will read
// (4/64 of the pixels for d = 8, 4/16 for d = 4), then average. Nothing at full resolution is written outside
// the input of the last block. The FP16 roundings of the graph (output of Resize, Mul, Add, Cast, Sigmoid…)
// are reproduced at the same places. One intended exception: the grid of the warps, computed in FP32 from the
// position in pixels and not read from the FP16 grid of the v1 input. The difference from the graph comes
// from there and from the order of the sums.
//
// X_k and Y_k are stored in planes (pitch 0, NCHW) or per pixel (pitch > 0: the pixel's channels follow each
// other, padded with zeros up to pitch, a multiple of 8). The second, HWC8 in FP16, is that of the native
// convolution blocks: they read and write them as they are, without the reformatting copies that took 41 % of
// the last block in TensorRT's time (docs/interpolation.md). The engine always stores them per pixel, with
// the encodings grouped per pixel (encode_hwc4); the planes only serve the parity tests against the
// reference.

#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>

// --- Fused RIFE kernels ---

namespace kirari::gpu::cuda {

// A flow source: the Y output of a block (52 channels, yh × yw), whose DepthToSpace Z (13 channels, 2 yh × 2
// yw) is upscaled ×scale to full resolution.
struct FusedFlowSource {
  const void* y = nullptr;  // FP16
  int height = 0;           // yh
  int width = 0;            // yw
  int scale = 1;            // factor of the block's output Resize (8 to 1, a power of two)
  int pitch = 0;            // 0: planes; otherwise channels per pixel (56 in HWC8)
};

// The input X_0 (15 channels): 2 × 2 mean of frame A, frame B, their encodings and the instant.
struct FusedEntryParams {
  int height = 0;  // full resolution
  int width = 0;
  int reduce = 8;  // d_0
  int out_height = 0;
  int out_width = 0;
  const void* input = nullptr;     // 11 plans height × width, FP16
  const void* encode = nullptr;    // 4 planes: A's encoding
  const void* encode_b = nullptr;  // 4 planes: B's (two slots that alternate, without a copy)
  void* x = nullptr;               // 15 × out_height × out_width
  int x_pitch = 0;                 // 0: planes; 16: per pixel (HWC8)
  bool encode_hwc4 = false;        // false: four planes
};

// The native glue of the last block only writes its four flow channels, grouped per pixel.
inline constexpr int kRifeCompactFlowPitch = 4;

// The input X_k of a block k ≥ 1 (28 channels): flow accumulated over blocks 0 to k-1, warp of the frames and
// their encodings, mask and attributes of block k-1.
struct FusedGlueParams {
  int height = 0;
  int width = 0;
  int reduce = 1;  // d_k
  int out_height = 0;
  int out_width = 0;
  int flows = 0;                // blocks 0 to flows-1: 1 to 4
  FusedFlowSource source[4]{};  // NOLINT(modernize-avoid-c-arrays): std::array cannot be called from a kernel
  const void* input = nullptr;
  const void* encode = nullptr;    // A
  const void* encode_b = nullptr;  // B
  void* x = nullptr;
  int x_pitch = 0;           // 0: planes; 32: HWC8; 4: flow only, native glue of the last block
  bool encode_hwc4 = false;  // false: four planes
};

// The end: the last block's flow added, then either the frame (warp of both frames, sigmoid mask, blend), or
// the final flow and the mask (RIFE's motion variant, whose warp the chain redoes).
struct FusedFinishParams {
  int height = 0;
  int width = 0;
  const void* input = nullptr;
  const void* x_last = nullptr;  // compact flow, or channels 24–27 of X
  const void* y_last = nullptr;  // output of the last block: 52 channels at (height / 2) × (width / 2)
  int y_height = 0;
  int y_width = 0;
  int x_pitch = 0;  // 0: planes; 32: HWC8; 4: compact flow
  int y_pitch = 0;
  void* image = nullptr;  // 3 planes, or null
  void* flow = nullptr;   // 4 planes (motion variant)
  void* mask = nullptr;   // 1 plane (motion variant)
  int cubic = 0;          // 1: warp of the frame in Catmull-Rom (kernels::RifeWarp), bilinear otherwise
  // The window of the source frame in the filled tensor (kernels::rife_window): the frame's warp is bounded
  // there, without reading the black border. The whole tensor if the caller does not know it.
  int window_left = 0;
  int window_top = 0;
  int window_width = 0;
  int window_height = 0;
};

// The window of p, or the whole tensor if it is empty (the caller does not know it): without this fallback,
// the tap clamped to [0, -1] and read before the plane. For the end and for the last native layer that does
// it.
inline FusedFinishParams with_window(FusedFinishParams p) {
  if (p.window_width <= 0 || p.window_height <= 0) {
    p.window_left = 0;
    p.window_top = 0;
    p.window_width = p.width;
    p.window_height = p.height;
  }
  return p;
}

cudaError_t launch_fused_entry(const FusedEntryParams& params, cudaStream_t stream);
cudaError_t launch_fused_glue(const FusedGlueParams& params, cudaStream_t stream);
cudaError_t launch_fused_finish(const FusedFinishParams& params, cudaStream_t stream);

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

// Area downscale of three FP16 RGB planes (kernels/spec/resample.h): each output pixel averages the footprint
// [x·sx, (x+1)·sx) × [y·sy, (y+1)·sy) of the input, each pixel weighted by its overlap. The pair scale
// (upscale_half.cpp) thus halves a and b before the second RIFE.
struct AreaReduceParams {
  const void* in = nullptr;  // 1 × 3 × in_height × in_width, FP16
  int in_width = 0;
  int in_height = 0;
  void* out = nullptr;  // 1 × 3 × out_height × out_width, FP16, at most the size of the input
  int out_width = 0;
  int out_height = 0;
};

cudaError_t launch_area_reduce(const AreaReduceParams& params, cudaStream_t stream);

// Spline36 upscale (kernels/spec/resample.h, support 3, six taps per axis, mirrored edges, centres aligned as
// in zimg): the middle frame of GMFSS, made at RIFE's size, brought to the working size for the warp
// (upscale_gmfss.cpp, make_middle). Same fields as the downscale, the output at least as large.
cudaError_t launch_spline36_enlarge(const AreaReduceParams& params, cudaStream_t stream);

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
