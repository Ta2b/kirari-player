// Sonde privée de la tête B4 existante. Le même fichier fournit le témoin compilé.
#include "gpu/cuda/backend/rife_native_finish.cu"

namespace kirari::gpu::cuda::rife_native {
namespace {

using F16Fragment = Frag<Acc::kF16>;
using PhaseAcc = F16Fragment[2][4];

__device__ __forceinline__ void apply_phase(F16Fragment (&acc)[4], const std::uint32_t (&a)[4],
                                             const uint4 lo, const uint4 hi) {
  acc[0].mma(a, lo.x, lo.y);
  acc[1].mma(a, lo.z, lo.w);
  acc[2].mma(a, hi.x, hi.y);
  acc[3].mma(a, hi.z, hi.w);
}

__global__ void __launch_bounds__(kThreads, 2) finish_horizontal_pair(Params p, FusedFinishParams f) {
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
  for (int py = 0; py < 2; ++py) {
    const int phase = py * 2;
    const int z_left = phase * p.tiles;
    const int z_right = z_left + p.tiles;
    const auto* left_weights = p.w + static_cast<long>(z_left) * 4 * 2 * 2 * 32 + lane;
    const auto* right_weights = p.w + static_cast<long>(z_right) * 4 * 2 * 2 * 32 + lane;
    PhaseAcc left, right;
#pragma unroll
    for (int frag = 0; frag < 2; ++frag) {
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        left[frag][n].clear();
        right[frag][n].clear();
      }
    }

#pragma unroll 1
    for (int dy = 0; dy < 2; ++dy) {
      const int row = warp + py + dy;
#pragma unroll
      for (int col = 0; col < 3; ++col) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          // La colonne centrale alimente la dernière prise de gauche et la première de droite.
          uint4 left_lo{}, left_hi{}, right_lo{}, right_hi{};
          if (col < 2) {
            const auto* at = left_weights + ((dy * 2 + col) * 2 + sub) * 64;
            left_lo = __ldg(at);
            left_hi = __ldg(at + 32);
          }
          if (col > 0) {
            const auto* at = right_weights + ((dy * 2 + col - 1) * 2 + sub) * 64;
            right_lo = __ldg(at);
            right_hi = __ldg(at + 32);
          }
#pragma unroll
          for (int frag = 0; frag < 2; ++frag) {
            std::uint32_t a[4];
            ldmatrix4(a, base + static_cast<std::uint32_t>(
                                   ((row * kColsIn + col + 16 * frag) * kLd + sub * 16) * 2));
            if (col < 2) apply_phase(left[frag], a, left_lo, left_hi);
            if (col > 0) apply_phase(right[frag], a, right_lo, right_hi);
          }
        }
      }
    }

    if (py != 0) __syncthreads();
    stage<kCT, 1, Acc::kF16>(left, output, p.bias + static_cast<long>(z_left) * kCT, warp, lane);
    __syncthreads();
    finish_tile<1>(output, p, f, y, x, phase);
    __syncthreads();
    stage<kCT, 1, Acc::kF16>(right, output, p.bias + static_cast<long>(z_right) * kCT, warp, lane);
    __syncthreads();
    finish_tile<1>(output, p, f, y, x, phase + 1);
  }
}

}  // namespace

cudaError_t probe_finish_four(bool share_horizontal, const Params& p, const FusedFinishParams& f,
                              cudaStream_t stream) {
  if (p.ow != 480 || p.oh != 272 || p.iw != p.ow || p.ih != p.oh || p.cin != 32 || p.in_ld != 32 ||
      p.tiles != 2 || p.ksplit != 1 || p.in_slope != 1.F || f.width != 4 * p.ow || f.height != 4 * p.oh ||
      f.x_pitch != 4 || f.image != nullptr || !p.in || !p.w || !p.bias || !f.x_last || !f.flow || !f.mask)
    return cudaErrorInvalidValue;
  const dim3 grid(15, 68, 1);
  if (share_horizontal) {
    constexpr int kSmem = ((kWarps + 2) * (kTW + 2) + kWarps * kTW) * (kCT + 8) * 2;
    finish_horizontal_pair<<<grid, kThreads, kSmem, stream>>>(p, f);
  } else {
    finish_four_phases(grid, 0, stream, p, f);
  }
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda::rife_native
