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

__device__ __forceinline__ float pan_luma(const __half* img, int plane, int width, int x, int y) {
  const int i = y * width + x;
  return kernels::kPanLumaR * __half2float(__ldg(img + i)) +
         kernels::kPanLumaG * __half2float(__ldg(img + plane + i)) +
         kernels::kPanLumaB * __half2float(__ldg(img + 2 * plane + i));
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
constexpr int kPanWarps = kPanThreads / 32;
constexpr int kPanPerThread = kernels::kPanGrid * kernels::kPanGrid / kPanThreads;

__device__ __forceinline__ float pan_warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffU, v, offset);
  return v;
}

__global__ void __launch_bounds__(kPanThreads) pan_global(WarpBlendParams p, float* out) {
  __shared__ float hessian[3][kPanWarps];
  __shared__ float rhs[2][kPanWarps];
  __shared__ float shift[3];
  __shared__ float inv[3];
  const int tid = static_cast<int>(threadIdx.y * blockDim.x + threadIdx.x);
  const int warp = tid >> 5, lane = tid & 31;
  const auto* a = static_cast<const __half*>(p.a);
  const auto* b = static_cast<const __half*>(p.b);
  const int plane = p.width * p.height;
  float la[kPanPerThread];
  float gx[kPanPerThread];
  float gy[kPanPerThread];
  int px[kPanPerThread];
  int py[kPanPerThread];
  float h0 = 0.0F, h1 = 0.0F, h2 = 0.0F;
  for (int k = 0; k < kPanPerThread; ++k) {
    const int q = tid + k * kPanThreads;
    px[k] = pan_point(q % kernels::kPanGrid, p.width);
    py[k] = pan_point(q / kernels::kPanGrid, p.height);
    la[k] = pan_luma(a, plane, p.width, px[k], py[k]);
    gx[k] = 0.5F *
            (pan_luma(a, plane, p.width, px[k] + 1, py[k]) - pan_luma(a, plane, p.width, px[k] - 1, py[k]));
    gy[k] = 0.5F *
            (pan_luma(a, plane, p.width, px[k], py[k] + 1) - pan_luma(a, plane, p.width, px[k], py[k] - 1));
    h0 += gx[k] * gx[k];
    h1 += gx[k] * gy[k];
    h2 += gy[k] * gy[k];
  }
  h0 = pan_warp_sum(h0);
  h1 = pan_warp_sum(h1);
  h2 = pan_warp_sum(h2);
  if (lane == 0) {
    hessian[0][warp] = h0;
    hessian[1][warp] = h1;
    hessian[2][warp] = h2;
  }
  __syncthreads();
  if (tid == 0) {
    float sxx = 0.0F, sxy = 0.0F, syy = 0.0F;
#pragma unroll
    for (int w = 0; w < kPanWarps; ++w) {
      sxx += hessian[0][w];
      sxy += hessian[1][w];
      syy += hessian[2][w];
    }
    const float det = sxx * syy - sxy * sxy;
    const bool valid = det > kernels::kPanDetRatio * (sxx + syy) * (sxx + syy) && det > 0.0F;
    shift[0] = 0.0F;
    shift[1] = 0.0F;
    shift[2] = valid ? 1.0F : 0.0F;
    if (valid) {
      const float rdet = 1.0F / det;
      inv[0] = syy * rdet;
      inv[1] = -sxy * rdet;
      inv[2] = sxx * rdet;
    }
  }
  __syncthreads();
  if (shift[2] >= 0.5F) {
    for (int it = 0; it < kernels::kPanIterations; ++it) {
      const float dx = shift[0];
      const float dy = shift[1];
      float bx = 0.0F, by = 0.0F;
      for (int k = 0; k < kPanPerThread; ++k) {
        const float r = pan_luma_bilinear(b, plane, p.width, p.height, static_cast<float>(px[k]) + dx,
                                          static_cast<float>(py[k]) + dy) -
                        la[k];
        bx += gx[k] * r;
        by += gy[k] * r;
      }
      bx = pan_warp_sum(bx);
      by = pan_warp_sum(by);
      if (lane == 0) {
        rhs[0][warp] = bx;
        rhs[1][warp] = by;
      }
      __syncthreads();
      if (tid == 0) {
        float sxr = 0.0F, syr = 0.0F;
#pragma unroll
        for (int w = 0; w < kPanWarps; ++w) {
          sxr += rhs[0][w];
          syr += rhs[1][w];
        }
        shift[0] = dx - (inv[0] * sxr + inv[1] * syr);
        shift[1] = dy - (inv[1] * sxr + inv[2] * syr);
      }
      __syncthreads();
    }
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
