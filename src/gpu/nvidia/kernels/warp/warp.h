// The CUDA warp, host side: the library's generic warp, then the final warp and the blend of two frames. The
// kernels and the taps: warp.cu, warp.cuh.
#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>

#include "gpu/nvidia/io/ring_surface.h"

namespace kirari::gpu::cuda {

// --- Generic warp (library) ---
//
// CUDA warp library, host side: the generic warp of a frame by a flow from any source and at any scale, with
// an optional confidence mask. The specialized kernels (the glue of fused RIFE) take the bricks of warp.cuh
// directly; this entry point serves the clients that do not need a kernel of their own: TemporalFix,
// composition by layers, tile shifting, the NVOF flow bench.

// A flow. Either an FP16 tensor (dx, dy at channels channel and channel + 1) of height × width points, stored
// in planes (pitch 0) or per point (pitch channels), upscaled by a factor scale up to the frame in half-pixel
// bilinear (RIFE's Resize) and multiplied by gain: the output of a RIFE block (gain = scale), an NVOF flow on
// a grid of 4 (scale 4, gain 1: already in frame pixels), a flow to another instant (gain t). Or, planes
// null, an affine motion evaluated at the pixel (camera):
//   dx = affine[0] + affine[1] x + affine[2] y,  dy = affine[3] + affine[4] x + affine[5] y.
struct WarpFlow {
  const void* planes = nullptr;
  int height = 0;
  int width = 0;
  int pitch = 0;
  int channel = 0;
  int scale = 1;
  float gain = 1.0F;
  float affine[6] = {};  // NOLINT(modernize-avoid-c-arrays): passed as is to the kernel
};

struct WarpPlanesParams {
  const void* image = nullptr;  // channel planes, FP16, height × width
  int channels = 0;             // 1 to 16
  int height = 0;
  int width = 0;
  // The readable window of the frame (without the border of a filled tensor); empty: the whole frame.
  int window_left = 0;
  int window_top = 0;
  int window_width = 0;
  int window_height = 0;
  WarpFlow flow;
  // Confidence (optional): an FP16 plane on the grid of the tensor flow (same size, same scale), read like it
  // and clamped to [0, 1]. With fallback (channels planes of the frame's size, for example the undisplaced
  // frame), the output is c · warp + (1 − c) · fallback at the point read; confidence_out, if given, receives
  // c at the output size.
  const void* confidence = nullptr;
  const void* fallback = nullptr;
  void* confidence_out = nullptr;
  int cubic = 0;   // 1: clamped Catmull-Rom (kernels::RifeWarp), bilinear otherwise
  int reduce = 1;  // d: output (height / d) × (width / d), mean of the 2 × 2 points d x + d/2 − 1 + {0, 1}
  void* out = nullptr;
  int out_pitch = 0;  // 0: planes; otherwise channels per pixel (at least channels)
};

// cudaErrorInvalidValue, without launching anything: empty or out-of-bounds shape (1 to 16 planes, d = 1 or
// even, non-empty output, out_pitch ≥ channels), window outside the frame, tensor flow without a grid or
// whose dx, dy go beyond the pitch, confidence on an affine flow.
cudaError_t launch_warp_planes(const WarpPlanesParams& params, cudaStream_t stream);

// --- Final warp and blend ---
//
// CUDA kernels of the backward warp by flow and of the blend of two frames (kernels/spec/warp.h, reference
// kernels/ref/warp.cpp): the motion output by RIFE's "motion" variant (1 × 4 flow, 1 × 1 mask, planes filled
// by rife_geometry, frame window inside) warps two FP16 RGB frames of the output size, equal to or larger
// than the window (motion estimated at 720p, frames at 1080p).

struct WarpBlendParams {
  const void* a = nullptr;  // 1 × 3 × height × width, FP16
  const void* b = nullptr;
  int width = 0;
  int height = 0;
  const void* flow = nullptr;  // 1 × 4 × plane_height × plane_width, FP16 (f0x, f0y, f1x, f1y)
  const void* mask = nullptr;  // 1 × 1 × plane_height × plane_width, FP16
  int plane_width = 0;
  int plane_height = 0;
  int window_x = 0;  // the frame within the motion planes
  int window_y = 0;
  int window_width = 0;
  int window_height = 0;
  float time = 0.5F;         // instant of the output
  bool cubic = false;        // frames read in Catmull-Rom (kernels::RifeWarp), bilinear otherwise
  bool from_middle = false;  // motion estimated in the middle, output at time (adjusted blend law)
  // The instant of the flow read, which the global motion follows (kernels/spec/warp_pan.h): 0.5 (the
  // middle), or time when the flow is that of time outside from_middle (DistilDRBA, direct RIFE). Computed by
  // the host: the Catmull-Rom filtered kernel then keeps its registers without spilling (sm_120,
  // --warn-on-spills).
  float pan_time = 0.5F;
  // Keep poses (kernels/spec/poses.h, with from_middle): the instant of each pixel set from the motion of the
  // previous pair, same planes and same window as flow; previous_flow null: the previous pair was held.
  bool keep_poses = false;
  // Global motion (kernels/spec/warp_pan.h): the estimate of the pair (dx, dy, reliable), written by
  // launch_pan_global on the same queue; null: RIFE's flow as is. Ignored when keep_poses.
  const float* pan = nullptr;
  const void* previous_flow = nullptr;
  // Not null with keep_poses: the set instant of each point of the motion (window_width × window_height,
  // float), computed once by launch_pose_field at the flow's resolution, which the warp reads bilinearly
  // instead of redoing pose_time_at at each output pixel (trial "pose instant at the flow", kTrialPoseField).
  // Changes the image: the instant is interpolated between the flow's points.
  const float* pose_field = nullptr;
  void* out = nullptr;  // 1 × 3 × height × width, FP16
  // Not null: the output goes into this RGBA16 UNORM slot of the ring (width × height), at the code
  // write_rgba16 would write from out, and out is not written.
  RingSurface surface{};  // ring slot (ring_surface.h); object 0: none
};

cudaError_t launch_warp_blend(const WarpBlendParams& params, cudaStream_t stream);
// The set pose instant at each point of the motion window (pose_field of params, ignored here), into out
// (window_width × window_height float). params.keep_poses and from_middle expected.
cudaError_t launch_pose_field(const WarpBlendParams& params, float* out, cudaStream_t stream);
// These two launchers share the same queue. The interleaved buffer is 8-byte aligned.
cudaError_t launch_pack_warp_rgb(const void* src, void* dst, std::size_t pixels, cudaStream_t stream);
cudaError_t launch_warp_blend_packed(const WarpBlendParams& params, cudaStream_t stream);

// Global motion of the pair (a and b of params, kernels/spec/warp_pan.h) into out[0..2]: dx, dy and 1 if the
// estimate is reliable, 0 otherwise. A single block; pan of params is not read.
cudaError_t launch_pan_global(const WarpBlendParams& params, float* out, cudaStream_t stream);

// Histogram of the largest |displacement| of the 4 flow planes at each point of the window
// (kernels::flow_bin, quarter-pixel bins), added into result[0 .. kernels::kFlowBins - 1]: kFlowBins counters
// (1 KB) the caller allocates and resets; the host takes the percentile from them.
struct FlowMaxParams {
  const void* flow = nullptr;
  int plane_width = 0;
  int plane_height = 0;
  int window_x = 0;
  int window_y = 0;
  int window_width = 0;
  int window_height = 0;
  unsigned int* result = nullptr;
};

cudaError_t launch_flow_max(const FlowMaxParams& params, cudaStream_t stream);

}  // namespace kirari::gpu::cuda
