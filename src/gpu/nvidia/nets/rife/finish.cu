// The last layer of the last block of the native RIFE, end included (nets/rife/plan.h, pick_finish). This
// layer, the 4 × 4 stride-2 transpose, used to write Y (52 channels, 56 stored, at half the full resolution:
// 58 MB at 1920 × 1088), of which the end (fused_finish) only read back the first 20: the block's flow and
// its mask, in four parities. Here the layer only computes its first tile of 32 channels and does the end in
// its epilogue, from the shared memory where stage put it: the sums of conv_kernel (same tile, same order),
// the same FP16 rounding as when Y was written, then the end's functions (nets/rife/fused.cuh). The output is
// therefore that of the layer followed by fused_finish, to the bit; Y is not written.
#include <cstddef>

#include "gpu/nvidia/nets/rife/fused.cuh"
#include "gpu/nvidia/nets/rife/plan.h"

namespace kirari::gpu::cuda::rife_native {
namespace {

constexpr int kCT = 32;  // weight stride for the first tile of Y
constexpr int kUsedChannels = 20;
constexpr int kHeadFragments = (kUsedChannels + 7) / 8;
constexpr int kHeadPitch = 8 * kHeadFragments;

// The end on the output tile (o: shared memory at stride Pitch). Pixel (y, x) of the grid, at phase (py, px),
// is pixel (2y + py, 2x + px) of Y; its channel 4c + 2a + b is channel c of Z at the full-resolution point
// (2(2y + py) + a, 2(2x + px) + b). One thread per point; two neighbouring threads do two neighbouring points
// of a row.
template <int Rows, int Pitch = kCT + 8>
__device__ __forceinline__ void finish_tile(const __half* o, const Params& p, const FusedFinishParams& f,
                                            int ty0, int tx0, int phase) {
  constexpr int kTH = kWarps * Rows;
  const int py = phase >> 1, px = phase & 1;
  const std::size_t plane = static_cast<std::size_t>(f.height) * static_cast<std::size_t>(f.width);
  for (int i = static_cast<int>(threadIdx.x); i < kTH * kTW * 4; i += kThreads) {
    const int b = i & 1, col = (i >> 1) % kTW, rest = (i >> 1) / kTW;
    const int a = rest & 1, row = rest >> 1;
    const int gy = ty0 + row, gx = tx0 + col;
    if (gy >= p.oh || gx >= p.ow) continue;
    const int x = 2 * (2 * gx + px) + b, y = 2 * (2 * gy + py) + a;
    const __half* v = o + (row * kTW + col) * Pitch + 2 * a + b;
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

// The layer: phase blockIdx.z, its first tile of kCT channels (weights packed for kCT, p.tiles tiles per
// phase), whole K.
template <int Kc, int Rows, Acc A>
__global__ void __launch_bounds__(kThreads, 2) finish_conv_kernel(Params p, FusedFinishParams f) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto* s = reinterpret_cast<__half*>(smem_raw);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int ty0 = static_cast<int>(blockIdx.y) * kWarps * Rows, tx0 = static_cast<int>(blockIdx.x) * kTW;
  const int phase = static_cast<int>(blockIdx.z);
  Frag<A> acc[Rows * 2][kCT / 8];
  conv_sums<Kc, kCT, 2, 1, Rows, In::kNhwc, A, false>(acc, s, p, ty0, tx0, phase * p.tiles, 0, warp, lane);
  __syncthreads();  // the input tile is no longer read: shared memory receives the output
  stage<kCT, Rows, A>(acc, s, p.bias + static_cast<long>(phase) * p.tiles * kCT, warp, lane);
  __syncthreads();
  finish_tile<Rows>(s, p, f, ty0, tx0, phase);
}

template <int Kc, int Rows, Acc A>
void finish_one(dim3 grid, int smem, cudaStream_t stream, const Params& p, const FusedFinishParams& f) {
  finish_conv_kernel<Kc, Rows, A><<<grid, kThreads, static_cast<std::size_t>(smem), stream>>>(p, f);
}

template <int Rows, Acc A>
FinishLaunch by_slice(int kc) {
  if (kc == 16) return finish_one<16, Rows, A>;
  if (kc == 32) return finish_one<32, Rows, A>;
  if (kc == 64) return finish_one<64, Rows, A>;
  return nullptr;
}

// Only 24 channels, of which the 20 read by the final warp.
template <Acc A>
__device__ __forceinline__ void stage_head(const Frag<A> (&acc)[2][kHeadFragments], __half* output,
                                           const float* bias, int warp, int lane) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int f = 0; f < 2; ++f) {
    const int q = warp * kTW + 16 * f + g;
#pragma unroll
    for (int n = 0; n < kHeadFragments; ++n) {
      const int ch = n * 8 + 2 * t;
      const float2 b = __ldg(reinterpret_cast<const float2*>(bias + ch));
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float2 v = acc[f][n].pair(h);
        *reinterpret_cast<__half2*>(output + (q + 8 * h) * kHeadPitch + ch) = to_half2(v.x + b.x, v.y + b.y);
      }
    }
  }
}

// The four phases share the input, kept in shared memory until the last phase.
template <Acc A>
__global__ void __launch_bounds__(kThreads, 2) finish_four(Params p, FusedFinishParams f) {
  constexpr int kK = 32, kLd = kK + 8;
  constexpr int kRowsIn = kWarps + 2;
  constexpr int kColsIn = kTW + 2;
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
    Frag<A> acc[2][kHeadFragments];
#pragma unroll
    for (int frag = 0; frag < 2; ++frag)
#pragma unroll
      for (int n = 0; n < kHeadFragments; ++n) acc[frag][n].clear();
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
    finish_tile<1, kHeadPitch>(output, p, f, y, x, phase);
  }
}
template <Acc A>
void finish_four_phases(dim3 grid, int, cudaStream_t stream, const Params& p, const FusedFinishParams& f) {
  constexpr int kHeight = kWarps + 2;
  constexpr int kBytes = (kHeight * (kTW + 2) * (kCT + 8) + kWarps * kTW * kHeadPitch) * 2;
  grid.y = static_cast<unsigned>((p.oh + kWarps - 1) / kWarps);
  grid.z = 1;
  finish_four<A><<<grid, kThreads, kBytes, stream>>>(p, f);
}

}  // namespace

FinishLaunch pick_finish(ConvSums sums, int kc, int rows, bool shared_phases) {
  if (shared_phases && kc == 32) {
    if (sums == ConvSums::kF16 && rows == 1) return finish_four_phases<Acc::kF16>;
    if (sums == ConvSums::kF32 && rows == 2) return finish_four_phases<Acc::kF32>;
  }
  switch (sums) {
    case ConvSums::kF16:
      if (rows == 1) return by_slice<1, Acc::kF16>(kc);
      return rows == 2 ? by_slice<2, Acc::kF16>(kc) : nullptr;
    case ConvSums::kF32:
      return rows == 2 ? by_slice<2, Acc::kF32>(kc) : nullptr;
    case ConvSums::kMixed:
      return nullptr;  // never a head
  }
  return nullptr;
}

}  // namespace kirari::gpu::cuda::rife_native
