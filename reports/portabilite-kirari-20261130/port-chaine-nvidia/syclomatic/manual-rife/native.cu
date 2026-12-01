// SPDX-License-Identifier: MPL-2.0
// Instancie les fonctions exactes du lecteur, avec un lancement réservé au témoin.
#include "gpu/cuda/backend/rife_native_kernels.cuh"

namespace rn = kirari::gpu::cuda::rife_native;

template <int S, bool Blocked8, bool Ahead>
__global__ void native_slice(rn::Params params, float* output) {
  constexpr int kh = 3, kc = 16, cin = 32, ct = 16, rows = 1;
  constexpr int kcs = cin / kc;
  using G = rn::Geometry<kh, S, rows>;
  extern __shared__ __align__(16) unsigned char memory[];
  auto* staged = reinterpret_cast<__half*>(memory);
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  rn::Frag<rn::Acc::kF32> result[rows * 2][ct / 8];
  for (auto& f : result)
    for (auto& fragment : f)
      fragment.clear();
  for (int q = 0; q < kcs; ++q) {
    rn::load_nhwc<kc, S, G::kIR, G::kIC, Blocked8>(staged, params, q * kc, -1, -1);
    rn::cp_async_wait_all();
    __syncthreads();
    rn::accumulate<kc, ct, kh, S, rows, rn::Acc::kF32, Ahead>(
        result, staged, params.w, q, kcs, 0, kh * kh, warp, lane);
    __syncthreads();
  }
  for (int f = 0; f < rows * 2; ++f)
    for (int nt = 0; nt < ct / 8; ++nt)
      for (int v = 0; v < 4; ++v) {
        const int y = warp * rows + (f >> 1);
        const int x = 16 * (f & 1) + (lane >> 2) + 8 * (v >> 1);
        const int c = nt * 8 + 2 * (lane & 3) + (v & 1);
        output[(y * rn::kTW + x) * ct + c] = result[f][nt].r[v];
      }
}

template __global__ void native_slice<1, false, false>(rn::Params, float*);
template __global__ void native_slice<2, false, true>(rn::Params, float*);
template __global__ void native_slice<2, true, false>(rn::Params, float*);
