// The two ends of GMFSS's IFNet (ifnet_image.h). The warped values, the mask and the image are rounded to
// FP16 where the exported graph rounds them.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/resident.cuh"
#include "gpu/nvidia/kernels/texel.h"
#include "gpu/nvidia/kernels/warp/warp.cuh"
#include "gpu/nvidia/nets/gmfss/ifnet_image.h"

namespace kirari::gpu::cuda {
namespace {

constexpr int kThreads = 256, kBlockW = 32, kBlockH = 8;

unsigned blocks_for(int threads) {
  return static_cast<unsigned>((threads + kThreads - 1) / kThreads);
}

struct Kept {
  IfnetPair pair;
  std::uint32_t* colours[2];
};

// A thread has two pixels next to each other, of A, then of B.
__global__ void __launch_bounds__(kThreads) keep(const Kept p) {
  const int across = p.pair.width / 2, each = p.pair.height * across;
  const int i = static_cast<int>(blockIdx.x * kThreads + threadIdx.x);
  const bool first = i < each;
  const int at = first ? i : i - each, y = at / across, x = 2 * (at - y * across);
  if (at >= each) return;
  const auto* const planes = static_cast<const __half*>(first ? p.pair.images[0] : p.pair.images[1]);
  const auto two = [&](int c) {
    const long row = static_cast<long>(c * p.pair.height + y) * p.pair.width;
    return __ldg(reinterpret_cast<const std::uint32_t*>(planes + (row + x)));
  };
  const std::uint32_t r = two(0), g = two(1), b = two(2);
  constexpr unsigned kFirsts = 0x5410U, kSeconds = 0x7632U;  // the halves of two words
  *reinterpret_cast<uint4*>((first ? p.colours[0] : p.colours[1]) + 2 * (y * texel_row(p.pair.width) + x)) =
      make_uint4(__byte_perm(r, g, kFirsts), b & 0xffffU, __byte_perm(r, g, kSeconds), b >> 16U);
}

struct Warped {
  IfnetPair pair;
  IfnetMotion motion;
  __half* out;
};

__global__ void __launch_bounds__(kThreads) image(const Warped p) {
  using warp::rounded;
  const int width = p.pair.width, height = p.pair.height, plane = height * width;
  const int x = static_cast<int>(blockIdx.x * kBlockW + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * kBlockH + threadIdx.y);
  if (x >= width || y >= height) return;
  const int i = y * width + x;
  // The motion: that of the last block at the pixel, those of the others enlarged there.
  float sum[5] = {};
  const auto add = [&](int j, int at, float weight) {
    const uint2 flow = __ldg(static_cast<const uint2*>(p.motion.flow[j].data) + at);
    const float2 a = __half22float2(resident::as_half2(flow.x)),
                 b = __half22float2(resident::as_half2(flow.y));
    const float mask = __half2float(__ldg(static_cast<const __half*>(p.motion.mask[j]) + at));
    const float length = weight * static_cast<float>(8 >> j);
    sum[0] = fmaf(a.x, length, sum[0]);
    sum[1] = fmaf(a.y, length, sum[1]);
    sum[2] = fmaf(b.x, length, sum[2]);
    sum[3] = fmaf(b.y, length, sum[3]);
    sum[4] = fmaf(mask, weight, sum[4]);
  };
#pragma unroll
  for (int j = 0; j < kIfnetBlocks - 1; ++j) {
    const rife::FlowTable& table = p.motion.flow[j];
    const float unit = 1.F / static_cast<float>(8 >> j);
    const warp::Axis ax = warp::coarse_axis(x, unit, table.width),
                     ay = warp::coarse_axis(y, unit, table.height);
    add(j, ay.i0 * table.width + ax.i0, (1.F - ax.w) * (1.F - ay.w));
    add(j, ay.i0 * table.width + ax.i1, ax.w * (1.F - ay.w));
    add(j, ay.i1 * table.width + ax.i0, (1.F - ax.w) * ay.w);
    add(j, ay.i1 * table.width + ax.i1, ax.w * ay.w);
  }
  add(kIfnetBlocks - 1, i, 1.F);
  const warp::Bounds all{0, 0, width, height};
  const warp::Tap taps[2] = {warp::tap_at(x, y, sum[0], sum[1], all),
                             warp::tap_at(x, y, sum[2], sum[3], all)};
  constexpr float kLog2e = 1.4426950408889634F;
  const float alpha = rounded(ptx::inverse_fast(1.F + ptx::exp2_fast(-kLog2e * sum[4]))),
              beta = rounded(1.F - alpha);
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const auto of = [&](int n) {
      return rounded(
          warp::bilinear(static_cast<const __half*>(p.pair.images[n]) + c * plane, taps[n], width));
    };
    p.out[c * plane + i] = __float2half_rn(rounded(of(0) * alpha) + rounded(of(1) * beta));
  }
}

}  // namespace

cudaError_t keep_pair(const IfnetPair& pair, const rife::Encoded& a, const rife::Encoded& b,
                      cudaStream_t stream) {
  keep<<<blocks_for(pair.height * pair.width), kThreads, 0, stream>>>(
      {.pair = pair, .colours = {a.colours[0], b.colours[0]}});
  return cudaGetLastError();
}

cudaError_t warp_pair(const IfnetPair& pair, const IfnetMotion& motion, void* out, cudaStream_t stream) {
  const dim3 block(kBlockW, kBlockH);
  const dim3 grid(static_cast<unsigned>((pair.width + kBlockW - 1) / kBlockW),
                  static_cast<unsigned>((pair.height + kBlockH - 1) / kBlockH));
  image<<<grid, block, 0, stream>>>({.pair = pair, .motion = motion, .out = static_cast<__half*>(out)});
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda
