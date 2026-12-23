// The global motion of a pair (kernels/spec/warp_pan.h, warp.h): one block of 16 × 16 threads over
// kPanGrid² points of the two images, reduced in shared memory. The validity only depends on the gradients of
// a: the same at each iteration.
#include <algorithm>
#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/warp/warp.h"
#include "kernels/spec/warp_pan.h"

namespace kirari::gpu::cuda {
namespace {

__device__ float pan_luma(const __half* img, int plane, int width, int x, int y) {
  const int i = y * width + x;
  return kernels::kPanLumaR * __half2float(img[i]) + kernels::kPanLumaG * __half2float(img[plane + i]) +
         kernels::kPanLumaB * __half2float(img[2 * plane + i]);
}

__device__ float pan_luma_bilinear(const __half* img, int plane, int width, int height, float x, float y) {
  x = fminf(fmaxf(x, 0.0F), static_cast<float>(width - 1));
  y = fminf(fmaxf(y, 0.0F), static_cast<float>(height - 1));
  const int x0 = static_cast<int>(x);
  const int y0 = static_cast<int>(y);
  const int x1 = min(x0 + 1, width - 1);
  const int y1 = min(y0 + 1, height - 1);
  const float fx = x - static_cast<float>(x0);
  const float fy = y - static_cast<float>(y0);
  const float top =
      pan_luma(img, plane, width, x0, y0) * (1.0F - fx) + pan_luma(img, plane, width, x1, y0) * fx;
  const float bottom =
      pan_luma(img, plane, width, x0, y1) * (1.0F - fx) + pan_luma(img, plane, width, x1, y1) * fx;
  return top * (1.0F - fy) + bottom * fy;
}

// kernels::pan_point, rewritten here (constexpr host function).
__device__ int pan_point(int i, int n) {
  const int m = max(4, n / 12);
  return m + (i * (n - 2 * m)) / kernels::kPanGrid;
}

constexpr int kPanSide = 16;
constexpr int kPanThreads = kPanSide * kPanSide;
constexpr int kPanPerThread = kernels::kPanGrid * kernels::kPanGrid / kPanThreads;

__global__ void __launch_bounds__(kPanThreads) pan_global(WarpBlendParams p, float* out) {
  __shared__ float sums[5][kPanThreads];
  __shared__ float shift[3];
  const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
  const auto* a = static_cast<const __half*>(p.a);
  const auto* b = static_cast<const __half*>(p.b);
  const int plane = p.width * p.height;
  float la[kPanPerThread];
  float gx[kPanPerThread];
  float gy[kPanPerThread];
  int px[kPanPerThread];
  int py[kPanPerThread];
  for (int k = 0; k < kPanPerThread; ++k) {
    const int q = tid + k * kPanThreads;
    px[k] = pan_point(q % kernels::kPanGrid, p.width);
    py[k] = pan_point(q / kernels::kPanGrid, p.height);
    la[k] = pan_luma(a, plane, p.width, px[k], py[k]);
    gx[k] = 0.5F *
            (pan_luma(a, plane, p.width, px[k] + 1, py[k]) - pan_luma(a, plane, p.width, px[k] - 1, py[k]));
    gy[k] = 0.5F *
            (pan_luma(a, plane, p.width, px[k], py[k] + 1) - pan_luma(a, plane, p.width, px[k], py[k] - 1));
  }
  if (tid == 0) {
    shift[0] = 0.0F;
    shift[1] = 0.0F;
    shift[2] = 0.0F;
  }
  __syncthreads();
  for (int it = 0; it < kernels::kPanIterations; ++it) {
    const float dx = shift[0];
    const float dy = shift[1];
    float s[5] = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    for (int k = 0; k < kPanPerThread; ++k) {
      const float r = pan_luma_bilinear(b, plane, p.width, p.height, static_cast<float>(px[k]) + dx,
                                        static_cast<float>(py[k]) + dy) -
                      la[k];
      s[0] += gx[k] * gx[k];
      s[1] += gx[k] * gy[k];
      s[2] += gy[k] * gy[k];
      s[3] += gx[k] * r;
      s[4] += gy[k] * r;
    }
    for (int c = 0; c < 5; ++c) sums[c][tid] = s[c];
    __syncthreads();
    for (int h = kPanThreads / 2; h > 0; h >>= 1) {
      if (tid < h)
        for (int c = 0; c < 5; ++c) sums[c][tid] += sums[c][tid + h];
      __syncthreads();
    }
    if (tid == 0) {
      const float sxx = sums[0][0];
      const float sxy = sums[1][0];
      const float syy = sums[2][0];
      const float det = sxx * syy - sxy * sxy;
      const bool valid = det > kernels::kPanDetRatio * (sxx + syy) * (sxx + syy) && det > 0.0F;
      if (valid) {
        shift[0] = dx - (syy * sums[3][0] - sxy * sums[4][0]) / det;
        shift[1] = dy - (sxx * sums[4][0] - sxy * sums[3][0]) / det;
      }
      shift[2] = valid ? 1.0F : 0.0F;
    }
    __syncthreads();
    if (shift[2] < 0.5F) break;
  }
  if (tid == 0) {
    out[0] = shift[0];
    out[1] = shift[1];
    out[2] = shift[2] > 0.5F && hypotf(shift[0], shift[1]) < kernels::kPanMaxShift ? 1.0F : 0.0F;
  }
}

}  // namespace

cudaError_t launch_pan_global(const WarpBlendParams& params, float* out, cudaStream_t stream) {
  if (params.width < 16 || params.height < 16) return cudaMemsetAsync(out, 0, 3 * sizeof(float), stream);
  pan_global<<<1, dim3(kPanSide, kPanSide), 0, stream>>>(params, out);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda
