// The motion of a pair as the CUDA engines write it (gpu::Motion) and as the kernels read it: the flow stored
// per point, f0x, f0y, f1x, f1y as four halves of one aligned word of 8 bytes, the mask in a plane. The final
// warp reads both between their points through the texture units, whose weights have 8 bits: a fetch each,
// instead of eight loads and their blends.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/kernels/warp/warp.cuh"
#include "gpu/nvidia/kernels/warp/warp.h"

namespace kirari::gpu::cuda::warp {

// --- By the points ---

// The flow at point i of the planes.
__device__ __forceinline__ float4 flow_point(const uint2* flow, unsigned i) {
  const uint2 v = __ldg(flow + i);
  const float2 a = ptx::unpack_half2(v.x);
  const float2 b = ptx::unpack_half2(v.y);
  return make_float4(a.x, a.y, b.x, b.y);
}

// The flow at point (x, y) of the window: that of motion, or another one in the same planes.
__device__ __forceinline__ float4 flow_point(const FlowPoints& motion, const void* flow, int x, int y) {
  return flow_point(static_cast<const uint2*>(flow),
                    static_cast<unsigned>((motion.window_y + y) * motion.plane_width + motion.window_x + x));
}

// Between the points, clamped to the window.
__device__ __forceinline__ float4 flow_at(const FlowPoints& motion, const void* flow, float x, float y) {
  const Tap t = tap_at(0, 0, x, y, {0, 0, motion.window_width, motion.window_height});
  const float4 a = flow_point(motion, flow, t.x0, t.y0);
  const float4 b = flow_point(motion, flow, t.x1, t.y0);
  const float4 c = flow_point(motion, flow, t.x0, t.y1);
  const float4 d = flow_point(motion, flow, t.x1, t.y1);
  return make_float4(blend(a.x, b.x, c.x, d.x, t.wx, t.wy), blend(a.y, b.y, c.y, d.y, t.wx, t.wy),
                     blend(a.z, b.z, c.z, d.z, t.wx, t.wy), blend(a.w, b.w, c.w, d.w, t.wx, t.wy));
}

// --- Through the texture units ---

// The frame's window in the planes of the motion, in texels: the centres of its first and of its last point.
struct MotionWindow {
  float left, top, right, bottom;

  __device__ __forceinline__ float2 clamped(float x, float y) const {
    return make_float2(fminf(fmaxf(x, left), right), fminf(fmaxf(y, top), bottom));
  }
};

__device__ __forceinline__ float4 flow_at(cudaTextureObject_t flow, const float2& at) {
  return tex2D<float4>(flow, at.x, at.y);
}

__device__ __forceinline__ float mask_at(cudaTextureObject_t mask, const float2& at) {
  return tex2D<float>(mask, at.x, at.y);
}

}  // namespace kirari::gpu::cuda::warp
