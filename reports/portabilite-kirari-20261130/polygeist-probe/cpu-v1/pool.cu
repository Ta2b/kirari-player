#include <cuda_fp16.h>
__global__ void pool_kernel(const __half* rgb, __half* image, int height, int width) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= width || y >= height) return;
  const int w2 = 2 * width;
  const long long plane2 = 4LL * height * width;
  const long long plane = static_cast<long long>(height) * width;
  for (int c = 0; c < 3; ++c) {
    const __half* p = rgb + c * plane2 + static_cast<long long>(2 * y) * w2 + 2 * x;
    const float sum = __half2float(p[0]) + __half2float(p[1]) + __half2float(p[w2]) + __half2float(p[w2 + 1]);
    image[c * plane + static_cast<long long>(y) * width + x] = __float2half_rn(0.25F * sum);
  }
}
