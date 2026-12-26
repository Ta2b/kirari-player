// Keep poses on GMFSS (kernels/spec/gmfss_poses.h): the ratios of a pair, then its motions scaled for an
// instant, which the splats of the fusion read (nets/gmfss/splat.h). Planar halves. Reference:
// kernels/ref/gmfss_poses.cpp. C++20: read by nvcc too.
#pragma once

#include <cuda_runtime_api.h>

#include "kernels/spec/gmfss_poses.h"

namespace kirari::gpu::cuda {

struct PoseRatiosParams {
  const void* before = nullptr;  // motion1_1 of the previous pair, 3 × height × width; null: it was held
  const void* from_a = nullptr;  // motion0_1 and motion1_1 of this one
  const void* from_b = nullptr;
  int width = 0;
  int height = 0;
  void* ratios = nullptr;  // 2 × height × width
};
cudaError_t launch_pose_ratios(const PoseRatiosParams& params, cudaStream_t stream);

struct PoseMotionParams {
  const void* ratios = nullptr;  // of the side: height · square × width · square
  const void* motion = nullptr;  // 3 × height × width
  int width = 0;
  int height = 0;
  int square = 1;  // points of the ratios under a point of the motion, along an axis
  kernels::GmfssPoseScale scale;
  void* out = nullptr;  // 3 × height × width
};
cudaError_t launch_pose_motion(const PoseMotionParams& params, cudaStream_t stream);

}  // namespace kirari::gpu::cuda
