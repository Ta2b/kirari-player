// The kernels of poses.h. One point per thread, in blocks of 32 × 8: neighbours read the same lines.
#include <cmath>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/nets/gmfss/poses.h"
#include "kernels/spec/gmfss.h"
#include "kernels/spec/poses.h"

namespace kirari::gpu::cuda {
namespace {

constexpr int kAcross = 32, kDown = 8;

dim3 blocks_for(int width, int height) {
  return dim3(static_cast<unsigned>((width + kAcross - 1) / kAcross),
              static_cast<unsigned>((height + kDown - 1) / kDown));
}

__device__ __forceinline__ float read(const void* planes, int at) {
  return __half2float(__ldg(static_cast<const __half*>(planes) + at));
}

__device__ __forceinline__ float length_at(const void* motion, int at, int plane) {
  const float fx = read(motion, at), fy = read(motion, plane + at);
  return ptx::sqrt_fast(fmaf(fx, fx, fy * fy));
}

__device__ __forceinline__ float ratio_at(const PoseRatiosParams& p, int x, int y) {
  const int plane = p.width * p.height, at = y * p.width + x;
  const float before = p.before != nullptr ? length_at(p.before, at, plane) : 0.F;
  const float now = length_at(p.from_a, at, plane);
  return (before + kernels::kPoseEpsilon) / (before + now + 2.F * kernels::kPoseEpsilon);
}

__global__ void __launch_bounds__(kAcross* kDown) pose_ratios(const PoseRatiosParams p) {
  const int x = static_cast<int>(blockIdx.x * kAcross + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * kDown + threadIdx.y);
  if (x >= p.width || y >= p.height) return;
  const int plane = p.width * p.height, at = y * p.width + x;
  auto* const out = static_cast<__half*>(p.ratios);
  out[at] = __float2half_rn(ratio_at(p, x, y));
  // NaN: 0, by fmaxf.
  const float cx =
      fminf(fmaxf(static_cast<float>(x) + read(p.from_b, at), 0.F), static_cast<float>(p.width - 1));
  const float cy =
      fminf(fmaxf(static_cast<float>(y) + read(p.from_b, plane + at), 0.F), static_cast<float>(p.height - 1));
  const int x0 = static_cast<int>(cx), y0 = static_cast<int>(cy);
  const int x1 = min(x0 + 1, p.width - 1), y1 = min(y0 + 1, p.height - 1);
  const float ax = cx - static_cast<float>(x0), ay = cy - static_cast<float>(y0);
  const float top = ratio_at(p, x0, y0) * (1.F - ax) + ratio_at(p, x1, y0) * ax;
  const float bottom = ratio_at(p, x0, y1) * (1.F - ax) + ratio_at(p, x1, y1) * ax;
  out[plane + at] = __float2half_rn(top * (1.F - ay) + bottom * ay);
}

__global__ void __launch_bounds__(kAcross* kDown) pose_motion(const PoseMotionParams p) {
  const int x = static_cast<int>(blockIdx.x * kAcross + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * kDown + threadIdx.y);
  if (x >= p.width || y >= p.height) return;
  const int plane = p.width * p.height, at = y * p.width + x, row = p.square * p.width;
  float sum = 0.F;
#pragma unroll 1
  for (int j = 0; j < p.square; ++j)
#pragma unroll 1
    for (int i = 0; i < p.square; ++i) sum += read(p.ratios, (p.square * y + j) * row + p.square * x + i);
  const float by = p.scale.offset + p.scale.gain * (sum / static_cast<float>(p.square * p.square));
  auto* const out = static_cast<__half*>(p.out);
  out[at] = __float2half_rn(read(p.motion, at) * by);
  out[plane + at] = __float2half_rn(read(p.motion, plane + at) * by);
  const float z =
      fminf(fmaxf(read(p.motion, 2 * plane + at), -kernels::kGmfssMetricLimit), kernels::kGmfssMetricLimit);
  out[2 * plane + at] = __float2half_rn(z * by);
}

}  // namespace

cudaError_t launch_pose_ratios(const PoseRatiosParams& params, cudaStream_t stream) {
  pose_ratios<<<blocks_for(params.width, params.height), dim3(kAcross, kDown), 0, stream>>>(params);
  return cudaGetLastError();
}

cudaError_t launch_pose_motion(const PoseMotionParams& params, cudaStream_t stream) {
  pose_motion<<<blocks_for(params.width, params.height), dim3(kAcross, kDown), 0, stream>>>(params);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda
