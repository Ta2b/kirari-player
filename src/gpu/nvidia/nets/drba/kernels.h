// CUDA kernels of fused DistilDRBA (kernels/spec/drba_fused.h): everything the network does outside
// convolution, between its four native convolution blocks.
//   pre   : 2 × 2 frame downscales (Resize of scale 1/s, half-pixel, linear = exact mean of two
//           rows and two columns) to X_2, X_1, X_0, and time planes of X_0, X_1, X_2;
//   post  : 2 × 2 downscales of the three encodings (encoder output, in X_2) to X_1 and X_0;
//   glue  : X_1 then X_2: output of the previous block upscaled ×2 (DepthToSpace, Resize), flow, grids,
//           GridSample of the frames and encodings, mask and attributes;
//   finish: output of block 2 upscaled ×t, flow, sigmoid of the mask, full-resolution warps, blend.
// The chosen side (frame 0 or 2 depending on tau) is read on the device (plane 6 of pair01): it changes at
// each frame. The FP16 roundings of the graph (outputs of Resize, Mul, Add, Cast, Sigmoid) are reproduced at
// the same places; the graph's Resize and GridSample are in FP32. So is the GridSample grid, from the
// position in pixels: there, the fused version follows the original network and not the shipped FP16 graph.
#pragma once

#include <cuda_runtime_api.h>

namespace kirari::gpu::cuda {

// The inputs X_0, X_1, X_2 (their 0-8 downscaled frames and time planes) from the pairs.
struct DrbaPreParams {
  int height = 0;  // full resolution
  int width = 0;
  int reduce0 = 0;  // s_0, s_1, s_2: the input downscales of the three blocks
  int reduce1 = 0;
  int reduce2 = 0;
  const void* pair01 = nullptr;  // 7 plans FP16
  const void* pair12 = nullptr;
  void* x0 = nullptr;
  void* x1 = nullptr;
  void* x2 = nullptr;
  bool times_only = false;   // the time planes only (same frames, another instant)
  bool scalar_time = false;  // rife_time only rewrote the first half-float; glue prepares X1 and X2
  bool compact_x2 = false;   // planar X2 holds 57 fixed planes and the time at plane 57
};

// The downscaled encodings of X_1 (channels 9-56, mean of pixels 2o, 2o+1) and of X_0 (4o+1, 4o+2) from the
// encoder output stored in X_2.
struct DrbaPostParams {
  int enc_height = 0;  // resolution of the encoding (H / t)
  int enc_width = 0;
  const void* x2 = nullptr;
  void* x1 = nullptr;
  void* x0 = nullptr;
};

// The input X_k (k = 1, 2): channels 57-94 (warps), 96-104 (mask, attributes), 105-108 (flow).
struct DrbaGlueParams {
  int height = 0;  // resolution of X_k
  int width = 0;
  const void* y = nullptr;  // output of block k-1: 52 channels at (height / 4) × (width / 4)
  const void* pair01 = nullptr;
  int full_height = 0;  // full resolution (the tau plane of pair01)
  int full_width = 0;
  void* x = nullptr;
  void* packed_x2 = nullptr;  // HWC8 109 planes, 112 values per pixel
  bool compact_time = false;  // the time is read from plane 57 of the compact buffer
  bool scalar_time = false;   // the time is read directly from pair01 then duplicated into X_k
};

struct DrbaFinishParams {
  int height = 0;
  int width = 0;
  int upscale = 4;          // t: upscale of the output of block 2
  const void* y = nullptr;  // output of block 2: 52 channels at (height / 2t) × (width / 2t)
  const void* pair01 = nullptr;
  const void* pair12 = nullptr;
  void* out = nullptr;         // 3 planes; nullptr: motion variant (flow and mask)
  void* flow = nullptr;        // motion variant: 4 planes, the full-resolution flow of the final warp
  void* mask = nullptr;        // 1 plane: the mask after sigmoid, weight of the centre frame
  int y_pitch = 0;             // HWC8 if not null, NCHW otherwise
  bool shared_resize = false;  // the shared tile of the final warp, measured at 1080p on Ada
};

cudaError_t launch_drba_pre(const DrbaPreParams& params, cudaStream_t stream);
cudaError_t launch_drba_post(const DrbaPostParams& params, cudaStream_t stream);
cudaError_t launch_drba_glue(const DrbaGlueParams& params, cudaStream_t stream);
// Planar variant B0 to B1. The caller filters Ada and the launcher checks the shape.
cudaError_t launch_drba_glue_b1_interleaved(const DrbaGlueParams& params, cudaStream_t stream);
cudaError_t launch_drba_pack_x2(const void* x2, void* packed, int height, int width, cudaStream_t stream);
// The generic direct path (all sizes): from NCHW planes to a per-pixel layout with pitch pitch (channels
// beyond channels at zero; pitch a multiple of 8, addresses aligned on 16 bytes), and the inverse.
cudaError_t launch_drba_planes_to_pixels(const void* planes, void* pixels, int channels, int pitch,
                                         int height, int width, cudaStream_t stream);
cudaError_t launch_drba_pixels_to_planes(const void* pixels, void* planes, int channels, int pitch,
                                         int height, int width, cudaStream_t stream);
cudaError_t launch_drba_finish(const DrbaFinishParams& params, cudaStream_t stream);

}  // namespace kirari::gpu::cuda
