// The created image (image.h), a thread per pixel. The warped values, the mask and the image are rounded to
// FP16 where the graph rounds them.
#include <cstddef>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/warp/motion.cuh"
#include "gpu/nvidia/kernels/warp/warp.cuh"
#include "gpu/nvidia/nets/rife/image.h"

namespace kirari::gpu::cuda::rife {
namespace {

constexpr int kThreads = 256;

template <kernels::RifeWarp Warp>
__global__ void __launch_bounds__(kThreads) image(const ImageParams p) {
  using warp::rounded;
  const int i = static_cast<int>(blockIdx.x * kThreads + threadIdx.x);
  const int plane = p.height * p.width;
  if (i >= plane) return;
  const int y = i / p.width, x = i % p.width;
  const warp::Bounds window{p.window.x, p.window.y, p.window.x + p.window.width,
                            p.window.y + p.window.height};
  const float4 flow = warp::flow_point(static_cast<const uint2*>(p.motion.flow), static_cast<unsigned>(i));
  const warp::Tap taps[2] = {warp::tap_at(x, y, flow.x, flow.y, window),
                             warp::tap_at(x, y, flow.z, flow.w, window)};
  const float mask = __half2float(__ldg(static_cast<const __half*>(p.motion.mask) + i));
  const float weights[2] = {mask, rounded(1.F - mask)};
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    float sum = 0.F;
#pragma unroll
    for (int n = 0; n < 2; ++n) {
      const __half* source =
          static_cast<const __half*>(p.images) + static_cast<std::size_t>(3 * n + c) * plane;
      const float v = Warp == kernels::RifeWarp::CatmullRom
                          ? warp::catmull_rom(source, taps[n], p.width, window)
                          : warp::bilinear(source, taps[n], p.width);
      sum += rounded(rounded(v) * weights[n]);
    }
    static_cast<__half*>(p.image)[static_cast<std::size_t>(c) * plane + i] = __float2half_rn(sum);
  }
}

}  // namespace

cudaError_t launch_image(const ImageParams& params, cudaStream_t stream) {
  const auto blocks = static_cast<unsigned>((params.height * params.width + kThreads - 1) / kThreads);
  if (params.warp == kernels::RifeWarp::CatmullRom)
    image<kernels::RifeWarp::CatmullRom><<<blocks, kThreads, 0, stream>>>(params);
  else
    image<kernels::RifeWarp::Bilinear><<<blocks, kThreads, 0, stream>>>(params);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda::rife
