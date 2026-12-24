// The CUDA warp, host side: the final warp and the blend of two frames (warp.cu, with the reads of motion.cuh
// and image.cuh) and the global motion of a pair (pan.cu). What it shares with the networks: warp.cuh.
#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>

#include "gpu/nvidia/io/ring_surface.h"

namespace kirari::gpu::cuda {

// --- Final warp and blend ---
//
// CUDA kernels of the backward warp by flow and of the blend of two frames (kernels/spec/warp.h, reference
// kernels/ref/warp.cpp): the motion output by RIFE's "motion" variant (1 × 4 flow, 1 × 1 mask, planes filled
// by rife_geometry, frame window inside) warps two FP16 RGB frames of the output size, equal to or larger
// than the window (motion estimated at 720p, frames at 1080p). A Catmull-Rom read is about twice as fast when
// the rows of the frames start on 8 bytes, that is a width multiple of 4.

// A motion as the texture units read it, bilinear (motion.cuh): the flow, four halves per point, f0x, f0y,
// f1x, f1y, and the mask, planes of the same size.
struct MotionTextures {
  cudaTextureObject_t flow = 0;
  cudaTextureObject_t mask = 0;
};

struct WarpBlendParams {
  const void* a = nullptr;  // 1 × 3 × height × width, FP16
  const void* b = nullptr;
  int width = 0;
  int height = 0;
  MotionTextures motion{};
  int window_x = 0;  // the frame within the motion planes
  int window_y = 0;
  int window_width = 0;
  int window_height = 0;
  float time = 0.5F;         // instant of the output
  bool cubic = false;        // frames read in Catmull-Rom (kernels::RifeWarp), bilinear otherwise
  bool from_middle = false;  // motion estimated in the middle, output at time (adjusted blend law)
  // The instant of the flow read, which the global motion follows (kernels/spec/warp_pan.h): 0.5 (the
  // middle), or time when the flow is that of time outside from_middle (DistilDRBA, direct RIFE).
  float pan_time = 0.5F;
  // Keep poses (kernels/spec/poses.h, from the motion of the middle): the instant of each pixel, set from the
  // motion of the previous pair, read in pose_field.
  bool keep_poses = false;
  // Global motion (kernels/spec/warp_pan.h): the estimate of the pair (dx, dy, reliable), written by
  // launch_pan_global on the same queue; null: RIFE's flow as is. Ignored when keep_poses.
  const float* pan = nullptr;
  // Expected with keep_poses: the instant of each point of the motion (window_width × window_height floats),
  // written by launch_pose_field, which the warp interpolates at each output pixel. The reference computes it
  // at the pixel; the loss is in docs/interpolation.md.
  const float* pose_field = nullptr;
  void* out = nullptr;  // 1 × 3 × height × width, FP16
  // Not null: the output goes into this RGBA16 UNORM slot of the ring (width × height), at the code
  // write_rgba16 would write from out, and out is not written.
  RingSurface surface{};  // ring slot (ring_surface.h); object 0: none
};

cudaError_t launch_warp_blend(const WarpBlendParams& params, cudaStream_t stream);
// Global motion of the pair (a and b of params, kernels/spec/warp_pan.h) into out[0..2]: dx, dy and 1 if the
// estimate is reliable, 0 otherwise. A single block; pan of params is not read.
cudaError_t launch_pan_global(const WarpBlendParams& params, float* out, cudaStream_t stream);

// --- The flow by its points ---

// Four FP16 per point (motion.cuh), plane_width points per row, and the frame's window in these planes.
struct FlowPoints {
  const void* flow = nullptr;
  int plane_width = 0;
  int window_x = 0;
  int window_y = 0;
  int window_width = 0;
  int window_height = 0;
};

// The instant that keeps the poses at each point of the window, for an output at time, into out (window_width
// × window_height floats). previous: the flow of the previous pair, in the same planes and the same window;
// null: that pair was held.
cudaError_t launch_pose_field(const FlowPoints& motion, const void* previous, float time, float* out,
                              cudaStream_t stream);

// Histogram of the largest |displacement| of the 4 values of the flow at each point of the window
// (kernels::flow_bin, quarter-pixel bins), added into result[0 .. kernels::kFlowBins - 1]: kFlowBins counters
// (1 KB) the caller allocates and resets; the host takes the percentile from them.
cudaError_t launch_flow_max(const FlowPoints& motion, unsigned int* result, cudaStream_t stream);

}  // namespace kirari::gpu::cuda
