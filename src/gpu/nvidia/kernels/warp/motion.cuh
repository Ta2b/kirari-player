// The motion of a pair as the CUDA engines write it (gpu::Motion) and as the final warp reads it: the flow
// stored per point, f0x, f0y, f1x, f1y as four halves of one aligned word of 8 bytes, the mask in a plane. A
// bilinear read of the flow costs four loads instead of the sixteen of four planes.
#pragma once

#include <cstddef>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/kernels/warp/warp.cuh"

namespace kirari::gpu::cuda::warp {

// --- Writing ---

// The flow of point i of the planes, out of an engine.
__device__ __forceinline__ void store_flow(void* flow, std::size_t i, float f0x, float f0y, float f1x,
                                           float f1y) {
  const __half2 a = __floats2half2_rn(f0x, f0y);
  const __half2 b = __floats2half2_rn(f1x, f1y);
  static_cast<uint2*>(flow)[i] =
      make_uint2(*reinterpret_cast<const unsigned*>(&a), *reinterpret_cast<const unsigned*>(&b));
}

// --- Reading ---

// The frame's window in the planes of the motion.
struct MotionWindow {
  int stride;  // width of the planes
  int x, y;    // the window's corner
  int width, height;
};

// A bilinear read at (x, y) of the window, clamped to it: the indices of the four points in the planes, the
// weights. The same for the flow, the mask and a plane of the window's own size.
struct MotionTap {
  unsigned p00, p01, p10, p11;
  float wx, wy;
};

__device__ __forceinline__ MotionTap motion_tap(const MotionWindow& w, float x, float y) {
  const Tap t = tap_at(0, 0, x, y, {0, 0, w.width, w.height});
  const auto top = static_cast<unsigned>((w.y + t.y0) * w.stride + w.x);
  const auto bottom = static_cast<unsigned>((w.y + t.y1) * w.stride + w.x);
  return {top + static_cast<unsigned>(t.x0),
          top + static_cast<unsigned>(t.x1),
          bottom + static_cast<unsigned>(t.x0),
          bottom + static_cast<unsigned>(t.x1),
          t.wx,
          t.wy};
}

__device__ __forceinline__ float4 flow_point(const uint2* flow, unsigned i) {
  const uint2 v = __ldg(flow + i);
  const float2 a = ptx::unpack_half2(v.x);
  const float2 b = ptx::unpack_half2(v.y);
  return make_float4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float4 flow_at(const uint2* flow, const MotionTap& t) {
  const float4 a = flow_point(flow, t.p00);
  const float4 b = flow_point(flow, t.p01);
  const float4 c = flow_point(flow, t.p10);
  const float4 d = flow_point(flow, t.p11);
  return make_float4(blend(a.x, b.x, c.x, d.x, t.wx, t.wy), blend(a.y, b.y, c.y, d.y, t.wx, t.wy),
                     blend(a.z, b.z, c.z, d.z, t.wx, t.wy), blend(a.w, b.w, c.w, d.w, t.wx, t.wy));
}

__device__ __forceinline__ float mask_at(const __half* mask, const MotionTap& t) {
  return blend(__half2float(__ldg(mask + t.p00)), __half2float(__ldg(mask + t.p01)),
               __half2float(__ldg(mask + t.p10)), __half2float(__ldg(mask + t.p11)), t.wx, t.wy);
}

}  // namespace kirari::gpu::cuda::warp
