// The last layer of the last block of RIFE, end of the network included (nets/rife/plan.h, launch_finish).
// The layer, a transposed 4 × 4 of stride 2, has 52 outputs by pixel, of which the end reads the first 20:
// the flow of the block and its mask, in four parities. Only those are computed, and the end is done from
// shared memory: that flow added to those of the blocks before, both frames warped by the sum, blended by the
// mask. The four phases of the transposed one read the same input: one block of threads keeps it in shared
// memory and does them one after the other.
#include <cstddef>

#include "gpu/nvidia/kernels/warp/motion.cuh"
#include "gpu/nvidia/kernels/warp/warp.cuh"
#include "gpu/nvidia/nets/rife/plan.h"

namespace kirari::gpu::cuda::rife_native {
namespace {

// --- The end at a pixel ---

// The flow of the blocks before the last at (x, y), in pixels: the tables enlarged there, and added.
__device__ __forceinline__ float4 flow_before(const FusedFinishParams& p, int x, int y) {
  float4 sum = make_float4(0.F, 0.F, 0.F, 0.F);
#pragma unroll
  for (int j = 0; j < rife::kFlowTables; ++j) {
    const rife::FlowTable& table = p.flow_before[j];
    const auto scale = static_cast<float>(8 >> j);
    const warp::Axis ax = warp::coarse_axis(x, 1.F / scale, table.width);
    const warp::Axis ay = warp::coarse_axis(y, 1.F / scale, table.height);
    const auto top = static_cast<unsigned>(ay.i0 * table.width),
               bottom = static_cast<unsigned>(ay.i1 * table.width);
    const auto left = static_cast<unsigned>(ax.i0), right = static_cast<unsigned>(ax.i1);
    const float4 v = warp::flow_at(static_cast<const uint2*>(table.data),
                                   {top + left, top + right, bottom + left, bottom + right, ax.w, ay.w});
    sum = make_float4(sum.x + v.x * scale, sum.y + v.y * scale, sum.z + v.z * scale, sum.w + v.w * scale);
  }
  return sum;
}

// z: the five channels of the last block at this point, its flow then the mask before the sigmoid. The mask
// and the images are rounded to FP16 where the graph rounds them.
__device__ __forceinline__ void end_at(const FusedFinishParams& p, int x, int y, const float (&z)[5]) {
  using warp::rounded;
  const auto plane = static_cast<std::size_t>(p.height) * static_cast<std::size_t>(p.width);
  const auto i =
      static_cast<std::size_t>(y) * static_cast<std::size_t>(p.width) + static_cast<std::size_t>(x);
  const float4 before = flow_before(p, x, y);
  const float flow[4] = {before.x + z[0], before.y + z[1], before.z + z[2], before.w + z[3]};
  const float mask = rounded(1.0F / (1.0F + __expf(-z[4])));
  if (p.image == nullptr) {  // motion variant
    warp::store_flow(p.flow, i, flow[0], flow[1], flow[2], flow[3]);
    static_cast<__half*>(p.mask)[i] = __float2half_rn(mask);
    return;
  }
  const auto* input = static_cast<const __half*>(p.input);
  float warped[2][3];
  const warp::Bounds window{p.window_left, p.window_top, p.window_left + p.window_width,
                            p.window_top + p.window_height};
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const warp::Tap tap = warp::tap_at(x, y, flow[2 * n], flow[2 * n + 1], window);
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
      const __half* source = input + static_cast<std::size_t>(3 * n + ch) * plane;
      warped[n][ch] = rounded(p.cubic != 0 ? warp::catmull_rom(source, tap, p.width, window)
                                           : warp::bilinear(source, tap, p.width));
    }
  }
  const float rest = rounded(1.0F - mask);
  auto* image = static_cast<__half*>(p.image);
#pragma unroll
  for (int ch = 0; ch < 3; ++ch)
    image[static_cast<std::size_t>(ch) * plane + i] =
        __float2half_rn(rounded(warped[0][ch] * mask) + rounded(warped[1][ch] * rest));
}

// --- The layer ---

constexpr int kCT = 32;  // the weights are packed for a tile of 32: the first one holds the channels read
constexpr int kUsedChannels = 20;
constexpr int kFragments = (kUsedChannels + 7) / 8;
constexpr int kPitch = 8 * kFragments;

// The end on the output tile (o: shared memory at stride kPitch). Pixel (y, x) of the grid, at phase (py,
// px), is pixel (2y + py, 2x + px) of Y; its channel 4c + 2a + b is channel c of Z at the full-resolution
// point (2(2y + py) + a, 2(2x + px) + b). One thread per point; two neighbouring threads do two neighbouring
// points of a row.
__device__ __forceinline__ void finish_tile(const __half* o, const Params& p, const FusedFinishParams& f,
                                            int ty0, int tx0, int phase) {
  const int py = phase >> 1, px = phase & 1;
  for (int i = static_cast<int>(threadIdx.x); i < kWarps * kTW * 4; i += kThreads) {
    const int b = i & 1, col = (i >> 1) % kTW, rest = (i >> 1) / kTW;
    const int a = rest & 1, row = rest >> 1;
    const int gy = ty0 + row, gx = tx0 + col;
    if (gy >= p.oh || gx >= p.ow) continue;
    const __half* v = o + (row * kTW + col) * kPitch + 2 * a + b;
    float z[5];
#pragma unroll
    for (int c = 0; c < 5; ++c) z[c] = __half2float(v[4 * c]);
    end_at(f, 2 * (2 * gx + px) + b, 2 * (2 * gy + py) + a, z);
  }
}

__device__ __forceinline__ void stage_head(const Frag<Acc::kF32> (&acc)[2][kFragments], __half* output,
                                           const float* bias, int warp, int lane) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int f = 0; f < 2; ++f) {
    const int q = warp * kTW + 16 * f + g;
#pragma unroll
    for (int n = 0; n < kFragments; ++n) {
      const int ch = n * 8 + 2 * t;
      const float2 b = __ldg(reinterpret_cast<const float2*>(bias + ch));
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float2 v = acc[f][n].pair(h);
        *reinterpret_cast<__half2*>(output + (q + 8 * h) * kPitch + ch) = to_half2(v.x + b.x, v.y + b.y);
      }
    }
  }
}

// The input tile, one row per warp: kernel 2 of the transpose, whose phases read one more row and one more
// column on either side.
constexpr int kK = kFinishChannels, kLd = kK + 8;
constexpr int kRowsIn = kWarps + 2, kColsIn = kTW + 2;

__global__ void __launch_bounds__(kThreads, 2) finish_kernel(Params p, FusedFinishParams f) {
  extern __shared__ __align__(16) unsigned char raw[];
  auto* input = reinterpret_cast<__half*>(raw);
  auto* output = input + kRowsIn * kColsIn * kLd;
  const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
  const int y = static_cast<int>(blockIdx.y) * kWarps;
  const int x = static_cast<int>(blockIdx.x) * kTW;
  load_nhwc<kK, 1, kRowsIn, kColsIn>(input, p, 0, y - 1, x - 1);
  cp_async_wait_all();
  __syncthreads();
  const auto base = smem_u32(input) + static_cast<std::uint32_t>(((lane & 15) * kLd + (lane >> 4) * 8) * 2);
#pragma unroll 1
  for (int phase = 0; phase < 4; ++phase) {
    const int z = phase * p.tiles;
    const auto* weights = p.w + static_cast<long>(z) * 4 * 2 * 2 * 32 + lane;
    Frag<Acc::kF32> acc[2][kFragments];
#pragma unroll
    for (int frag = 0; frag < 2; ++frag)
#pragma unroll
      for (int n = 0; n < kFragments; ++n) acc[frag][n].clear();
#pragma unroll 1
    for (int tap = 0; tap < 4; ++tap) {
      const int row = warp + (phase >> 1) + (tap >> 1);
      const int col = (phase & 1) + (tap & 1);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const auto* at = weights + (tap * 2 + sub) * 64;
        const uint4 lo = __ldg(at);
        const uint2 hi = __ldg(reinterpret_cast<const uint2*>(at + 32));
#pragma unroll
        for (int frag = 0; frag < 2; ++frag) {
          std::uint32_t a[4];
          ldmatrix4(
              a, base + static_cast<std::uint32_t>(((row * kColsIn + col + 16 * frag) * kLd + sub * 16) * 2));
          acc[frag][0].mma(a, lo.x, lo.y);
          acc[frag][1].mma(a, lo.z, lo.w);
          acc[frag][2].mma(a, hi.x, hi.y);
        }
      }
    }
    if (phase != 0) __syncthreads();  // the previous end has finished reading output
    stage_head(acc, output, p.bias + static_cast<long>(z) * kCT, warp, lane);
    __syncthreads();
    finish_tile(output, p, f, y, x, phase);
  }
}
}  // namespace

void launch_finish(cudaStream_t stream, const Params& p, const FusedFinishParams& f) {
  constexpr std::size_t kBytes = (kRowsIn * kColsIn * kLd + kWarps * kTW * kPitch) * sizeof(__half);
  static_assert(kBytes <= 48 * 1024);  // the launch does not ask for more than the default carveout
  const dim3 grid(static_cast<unsigned>((p.ow + kTW - 1) / kTW),
                  static_cast<unsigned>((p.oh + kWarps - 1) / kWarps));
  finish_kernel<<<grid, kThreads, kBytes, stream>>>(p, f);
}

}  // namespace kirari::gpu::cuda::rife_native
