// The last layer of the last block of the native RIFE, end included (nets/rife/plan.h, launch_finish). This
// layer, the 4 × 4 stride-2 transpose, used to write Y (52 channels, 56 stored, at half the full resolution:
// 58 MB at 1920 × 1088), of which the end (fused_finish) only read back the first 20: the block's flow and
// its mask, in four parities. Here the layer only computes those channels and does the end in its epilogue,
// from shared memory: the sums of conv_kernel (same order), the same FP16 rounding as when Y was written,
// then the end's functions (nets/rife/fused.cuh). The output is therefore that of the layer followed by
// fused_finish, to the bit; Y is not written. The four phases of the transpose read the same input: one block
// of threads keeps it in shared memory and does them one after the other.
#include <cstddef>

#include "gpu/nvidia/nets/rife/fused.cuh"
#include "gpu/nvidia/nets/rife/plan.h"

namespace kirari::gpu::cuda::rife_native {
namespace {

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
  const std::size_t plane = static_cast<std::size_t>(f.height) * static_cast<std::size_t>(f.width);
  for (int i = static_cast<int>(threadIdx.x); i < kWarps * kTW * 4; i += kThreads) {
    const int b = i & 1, col = (i >> 1) % kTW, rest = (i >> 1) / kTW;
    const int a = rest & 1, row = rest >> 1;
    const int gy = ty0 + row, gx = tx0 + col;
    if (gy >= p.oh || gx >= p.ow) continue;
    const int x = 2 * (2 * gx + px) + b, y = 2 * (2 * gy + py) + a;
    const __half* v = o + (row * kTW + col) * kPitch + 2 * a + b;
    float z[5];
#pragma unroll
    for (int c = 0; c < 5; ++c) z[c] = __half2float(v[4 * c]);
    const std::size_t pixel =
        static_cast<std::size_t>(y) * static_cast<std::size_t>(f.width) + static_cast<std::size_t>(x);
    float acc[4];
    finish::accumulated(f, pixel, plane, acc);
    finish::at(f, x, y, pixel, plane, acc, z);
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
