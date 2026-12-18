// The first convolution of a native TemporalFix block, glue included (tfix_glue_conv.h). The glue
// (glue_kernel) used to write X_level, 26 channels at stride 32 for the six supports, which this convolution
// read back: ~160 MB per window at level 2 at half size 1080p, a bandwidth-bound kernel (ncu). Here, each
// block computes its input tile (halo included) by tfix::glue_point, the same halves to the bit; a tile of 4
// × 32 stride-2 outputs reads 9 × 65 points, 14 % more than its 8 × 64. The rest is conv_native::conv_kernel:
// same sums in the same order, same output.
#include "gpu/nvidia/nets/tfix/tfix_glue.cuh"
#include "gpu/nvidia/nets/tfix/tfix_glue_conv.h"

namespace kirari::gpu::cuda {
namespace {

namespace cn = conv_native;

__constant__ int kFrame[kernels::kTfixSupports] = {0, 1, 2, 4, 5, 6};
__constant__ float kTimes[kernels::kTfixSupports] = {-1.0F,           -0.66650390625F, -0.333251953125F,
                                                     0.333251953125F, 0.66650390625F,  1.0F};

constexpr int kKc = 32;  // X_level: 26 channels padded to 32, a single slice
constexpr int kS = 2;
constexpr int kRows = 1;
constexpr int kKH = 3;
using G = cn::Geometry<kKH, kS, kRows>;

template <int CT, cn::Acc A>
__global__ void __launch_bounds__(cn::kThreads, 2)
    glue_conv_kernel(cn::BatchParams p, TfixShape s, int level) {
  constexpr int kLds = kKc + 8;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto* sm = reinterpret_cast<__half*>(smem_raw);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int ty0 = static_cast<int>(blockIdx.y) * cn::kWarps * kRows,
            tx0 = static_cast<int>(blockIdx.x) * cn::kTW;
  const int per = static_cast<int>(gridDim.z) / p.batch;  // output tiles of a support
  const int k = static_cast<int>(blockIdx.z) / per;
  const int tile = static_cast<int>(blockIdx.z) - k * per;
  cn::select_image(p, k, static_cast<long>(per) * CT);

  // The input tile: X_level computed on the fly, zeros outside the level. The block of the first output tile
  // whose core (the 8 × 64 points without halo) contains a point also writes its flow.
  const int y0 = ty0 * kS - 1, x0 = tx0 * kS - 1;
  const long long plane = static_cast<long long>(p.ih) * p.iw;
  const tfix::FlowView flow = level != 2       ? tfix::level2_flow<false>(s, plane, k, level)
                              : s.flow_compact ? tfix::level2_flow<true>(s, plane, k)
                                               : tfix::level2_flow<false>(s, plane, k);
  for (int q = static_cast<int>(threadIdx.x); q < G::kIR * G::kIC; q += cn::kThreads) {
    const int r = q / G::kIC, col = q - r * G::kIC;
    const int y = y0 + r, x = x0 + col;
    auto* to = reinterpret_cast<uint4*>(sm + (r * G::kIC + cn::smem_col<kS, G::kIC>(col)) * kLds);
    if (y < 0 || y >= p.ih || x < 0 || x >= p.iw) {
#pragma unroll
      for (int j = 0; j < kKc / 8; ++j) to[j] = make_uint4(0U, 0U, 0U, 0U);
      continue;
    }
    __half o[kernels::kTfixX];
    tfix::glue_point(s, level, k, kFrame[k], kTimes[k], x, y, o);
    __half padded[kKc];
#pragma unroll
    for (int c = 0; c < kKc; ++c) padded[c] = c < kernels::kTfixX ? o[c] : __float2half_rn(0.0F);
#pragma unroll
    for (int j = 0; j < kKc / 8; ++j) to[j] = reinterpret_cast<const uint4*>(padded)[j];
    if (tile == 0 && r >= 1 && r <= G::kTH * kS && col >= 1 && col <= cn::kTW * kS) {
      const long long at = static_cast<long long>(y) * p.iw + x;
      *reinterpret_cast<__half2*>(&flow.v(flow.c, at)) = __halves2half2(o[24], o[25]);
    }
  }
  __syncthreads();

  cn::Frag<A> acc[kRows * 2][CT / 8];
#pragma unroll
  for (int f = 0; f < kRows * 2; ++f)
#pragma unroll
    for (int nt = 0; nt < CT / 8; ++nt) acc[f][nt].clear();
  const int kcs = p.cin / 16;
  const uint4* w = p.w + static_cast<long>(tile) * kKH * kKH * kcs * (CT / 16) * 32;
  cn::accumulate<kKc, CT, kKH, kS, kRows, A, false>(acc, sm, w, 0, kcs, 0, kKH * kKH, warp, lane);
  __syncthreads();  // the input tile is no longer read: shared memory receives the output
  const int n0 = tile * CT;
  cn::stage<CT, kRows, A>(acc, sm, p.bias + n0, warp, lane);
  __syncthreads();
  cn::store<CT, kRows, cn::Out::kNhwc>(sm, p, ty0, tx0, 0, n0);
}

template <int CT, cn::Acc A>
void launch(dim3 grid, int smem, cudaStream_t stream, const cn::BatchParams& p, const TfixShape& shape,
            int level) {
  glue_conv_kernel<CT, A><<<grid, cn::kThreads, static_cast<std::size_t>(smem), stream>>>(p, shape, level);
}

template <cn::Acc A>
TfixGlueConvLaunch by_tile(int ct) {
  if (ct == 16) return launch<16, A>;
  if (ct == 32) return launch<32, A>;
  if constexpr (A == cn::Acc::kF16) {
    if (ct == 64) return launch<64, A>;
  }
  return nullptr;
}

}  // namespace

TfixGlueConvLaunch pick_tfix_glue_conv(ConvSums sums, int ct) {
  switch (sums) {
    case ConvSums::kF16:
      return by_tile<cn::Acc::kF16>(ct);
    case ConvSums::kMixed:
      return by_tile<cn::Acc::kMixed>(ct);
    case ConvSums::kF32:
      return by_tile<cn::Acc::kF32>(ct);
  }
  return nullptr;
}

}  // namespace kirari::gpu::cuda
