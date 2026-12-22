// RIFE kernels of the vertical slice (see nets/rife/kernels.h).
#include <cuda_fp16.h>

#include "gpu/nvidia/io/ordered_sum.cuh"
#include "gpu/nvidia/io/pixel_kernels.cuh"
#include "gpu/nvidia/nets/rife/kernels.h"

namespace kirari::gpu::cuda {
namespace {

constexpr int kBlock = 16;
constexpr int kTile = 16;      // block of held drawings (kernels::kHeldBlock)
constexpr int kTileRows = 16;  // threads per column of the block: 16 × 16 threads, one row each
static_assert(kBlock * kBlock == kPixelThreads && kTile * kTileRows == kPixelThreads);

dim3 grid_for(int width, int height) {
  return dim3(static_cast<unsigned>((width + kBlock - 1) / kBlock),
              static_cast<unsigned>((height + kBlock - 1) / kBlock));
}

__device__ std::size_t at(int x, int y, int width) {
  return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
}

__global__ void __launch_bounds__(kPixelThreads, kPixelBlocksPerSm) rife_input(RifeInputParams p) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.padded_width || y >= p.padded_height) return;
  const std::size_t plane =
      static_cast<std::size_t>(p.padded_width) * static_cast<std::size_t>(p.padded_height);
  const std::size_t i = at(x, y, p.padded_width);
  auto* out = static_cast<__half*>(p.input);
  const int ix = x - p.left;
  const int iy = y - p.top;
  const bool inside = p.replicate || (ix >= 0 && iy >= 0 && ix < p.width && iy < p.height);
  const std::size_t source_plane = static_cast<std::size_t>(p.width) * static_cast<std::size_t>(p.height);
  const std::size_t j = inside ? at(min(max(ix, 0), p.width - 1), min(max(iy, 0), p.height - 1), p.width) : 0;
  const auto* a = static_cast<const __half*>(p.a);
  const auto* b = static_cast<const __half*>(p.b);
  const __half black = __float2half_rn(p.black);
  for (int c = 0; c < 3; ++c) {
    out[static_cast<std::size_t>(c) * plane + i] =
        inside ? a[static_cast<std::size_t>(c) * source_plane + j] : black;
    out[static_cast<std::size_t>(3 + c) * plane + i] =
        inside ? b[static_cast<std::size_t>(c) * source_plane + j] : black;
  }
  if (p.planes <= 6) return;  // the two images only
  out[6 * plane + i] = __float2half_rn(p.time);
  if (p.planes < 11 || !p.mesh) return;  // RIFE v2: the grid is in the graph
  // kernels::rife_mesh and rife_mesh_step.
  out[7 * plane + i] =
      __float2half_rn(2.0F * static_cast<float>(x) / static_cast<float>(p.padded_width - 1) - 1.0F);
  out[8 * plane + i] =
      __float2half_rn(2.0F * static_cast<float>(y) / static_cast<float>(p.padded_height - 1) - 1.0F);
  out[9 * plane + i] = __float2half_rn(2.0F / static_cast<float>(p.padded_width - 1));
  out[10 * plane + i] = __float2half_rn(2.0F / static_cast<float>(p.padded_height - 1));
}

__global__ void __launch_bounds__(kPixelThreads, kPixelBlocksPerSm) rife_crop(RifeCropParams p) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.width || y >= p.height) return;
  const std::size_t in_plane =
      static_cast<std::size_t>(p.padded_width) * static_cast<std::size_t>(p.padded_height);
  const std::size_t out_plane = static_cast<std::size_t>(p.width) * static_cast<std::size_t>(p.height);
  const auto* in = static_cast<const __half*>(p.padded);
  auto* out = static_cast<__half*>(p.out);
  const std::size_t from = at(x + p.left, y + p.top, p.padded_width);
  const std::size_t to = at(x, y, p.width);
  for (int c = 0; c < 3; ++c)
    out[static_cast<std::size_t>(c) * out_plane + to] = in[static_cast<std::size_t>(c) * in_plane + from];
}

// Luma of the pointed pixel in plane R of three consecutive RGB planes, with the source's coefficients.
__device__ float luma(const __half* red, std::size_t plane, float kr, float kb) {
  return kr * __half2float(red[0]) + (1.0F - kr - kb) * __half2float(red[plane]) +
         kb * __half2float(red[2 * plane]);
}

// One CUDA block per block of 16 × 16 pixels, truncated at the borders.
__global__ void __launch_bounds__(kPixelThreads, kPixelBlocksPerSm) pair_diff(PairDiffParams p) {
  const int x = static_cast<int>(blockIdx.x) * kTile + static_cast<int>(threadIdx.x);
  const int y0 = static_cast<int>(blockIdx.y) * kTile;
  const std::size_t plane = static_cast<std::size_t>(p.width) * static_cast<std::size_t>(p.height);
  const auto* a = static_cast<const __half*>(p.a);
  const auto* b = static_cast<const __half*>(p.b);
  float sum = 0.0F;
  if (x < p.width) {
    // Pointers advanced by one row of threads: sm_120 otherwise keeps the 24 64-bit addresses of the four
    // unrolled rows and spills under the 64-register bound.
    const int last = min(y0 + kTile, p.height);
    const int first = y0 + static_cast<int>(threadIdx.y);
    const std::size_t step = static_cast<std::size_t>(kTileRows) * static_cast<std::size_t>(p.width);
    const std::size_t start = first < last ? at(x, first, p.width) : 0;
    const __half* pa = a + start;
    const __half* pb = b + start;
    for (int y = first; y < last; y += kTileRows) {
      sum += fabsf(luma(pa, plane, p.kr, p.kb) - luma(pb, plane, p.kr, p.kb));
      pa += step;
      pb += step;
    }
  }
  sum = block_reduce(sum, 0.0F, Sum{});
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    const int w = min(kTile, p.width - static_cast<int>(blockIdx.x) * kTile);
    const int h = min(kTile, p.height - y0);
    if (p.partials != nullptr)
      p.partials[blockIdx.y * gridDim.x + blockIdx.x] = sum;
    else
      atomicAdd(p.total, static_cast<double>(sum));
    const float mean = sum / static_cast<float>(w * h);
    const auto deviation = static_cast<unsigned int>(mean * p.levels * 256.0F);
    atomicMax(p.worst, deviation);
    if (p.blocks != nullptr) p.blocks[blockIdx.y * gridDim.x + blockIdx.x] = deviation;
  }
}

constexpr unsigned kTotalThreads = 256;

__global__ void __launch_bounds__(kTotalThreads)
    pair_total(const float* partials, unsigned count, double* total) {
  const double sum = ordered_sum<kTotalThreads>(partials, count, 1U);
  if (threadIdx.x == 0) *total = sum;
}

}  // namespace

cudaError_t launch_rife_input(const RifeInputParams& params, cudaStream_t stream) {
  rife_input<<<grid_for(params.padded_width, params.padded_height), dim3(kBlock, kBlock), 0, stream>>>(
      params);
  return cudaGetLastError();
}

cudaError_t launch_rife_crop(const RifeCropParams& params, cudaStream_t stream) {
  rife_crop<<<grid_for(params.width, params.height), dim3(kBlock, kBlock), 0, stream>>>(params);
  return cudaGetLastError();
}

cudaError_t launch_pair_diff(const PairDiffParams& params, cudaStream_t stream) {
  const dim3 grid(static_cast<unsigned>((params.width + kTile - 1) / kTile),
                  static_cast<unsigned>((params.height + kTile - 1) / kTile));
  pair_diff<<<grid, dim3(kTile, kTileRows), 0, stream>>>(params);
  if (params.partials != nullptr)
    pair_total<<<1, kTotalThreads, 0, stream>>>(params.partials, grid.x * grid.y, params.total);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda
