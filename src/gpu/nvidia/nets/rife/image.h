// The created image, for the variant of the fused network that gives it (gpu/nvidia/nets/rife/engine.h): both
// images warped by the motion of the last head and blended by its mask. The chain takes the motion instead
// and warps itself (kernels/warp/warp.h), except when asked for the network's own image. C++20: read by nvcc
// too.
#pragma once

#include <cuda_runtime_api.h>

#include "gpu/nvidia/nets/rife/head.h"
#include "kernels/spec/warp.h"

namespace kirari::gpu::cuda::rife {

struct ImageParams {
  int height = 0;
  int width = 0;
  const void* images = nullptr;  // both, three planes each
  Motion motion;
  // The source frame in the images (kernels::rife_window): the warp does not read the black around it.
  kernels::Window window;
  kernels::RifeWarp warp = kernels::RifeWarp::Bilinear;
  void* image = nullptr;  // three planes
};
cudaError_t launch_image(const ImageParams& params, cudaStream_t stream);

}  // namespace kirari::gpu::cuda::rife
