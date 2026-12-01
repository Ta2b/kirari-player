#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "gpu/cuda/backend/rife_native_kernels.dp.hpp"

namespace kirari::gpu::cuda::gmfss_shuffle_reuse {
namespace rn = rife_native;
inline constexpr int kRingRows = 128;

template <int Rows>
constexpr int smem_bytes() {
  using G = rn::Geometry<3, 1, Rows>;
  constexpr int in = G::kIR * G::kIC * (64 + 8) * sizeof(sycl::half);
  constexpr int out = G::kTH * rn::kTW * (64 + 8) * sizeof(sycl::half);
  return in + out;
}

// PixelShuffle(2) : le halo et le PReLU éventuel servent à plusieurs phases.
// Les poids, biais, ordre des sommes et stores sont ceux des phases indépendantes.
template <int Rows, int Phases, rn::Acc A, bool Ring>
/*
DPCT1110:12: The total declared local variable size in device function shuffle exceeds 128 bytes and may cause
high register pressure. Consult with your hardware vendor to find the total register size available and adjust
the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void shuffle(rn::Params p, int first_y, sycl::half* input, const sycl::nd_item<3>& item_ct1) {
  static_assert(Phases == 2 || Phases == 4);
  using G = rn::Geometry<3, 1, Rows>;
  constexpr int kKc = 64, kCt = 64, kSteps = kKc / 16;
  auto* output = input + G::kIR * G::kIC * (kKc + 8);
  const int warp = static_cast<int>(item_ct1.get_local_id(2)) / 32,
            lane = static_cast<int>(item_ct1.get_local_id(2)) % 32;
  const int y0 = first_y + static_cast<int>(item_ct1.get_group(1)) * G::kTH;
  const int x0 = static_cast<int>(item_ct1.get_group(2)) * rn::kTW;
  const int first = static_cast<int>(item_ct1.get_group(0)) * Phases;
  rn::load_nhwc<kKc, 1, G::kIR, G::kIC>(input, p, 0, y0 - 1, x0 - 1, item_ct1);
  rn::cp_async_wait_all();
  /*
  DPCT1065:38: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  if (p.in_slope != 1.F) {
    rn::prelu_tile<kKc, G::kIR * G::kIC>(input, p.in_slope, item_ct1);
    /*
    DPCT1118:9: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:39: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();
  }
#pragma unroll 1
  for (int phase = first; phase < first + Phases; ++phase) {
    rn::Frag<A> acc[Rows * 2][kCt / 8];
#pragma unroll
    for (int f = 0; f < Rows * 2; ++f)
#pragma unroll
      for (int nt = 0; nt < kCt / 8; ++nt) acc[f][nt].clear();
    const sycl::uint4* weights = p.w + phase * 9 * kSteps * (kCt / 16) * 32;
    rn::accumulate<kKc, kCt, 3, 1, Rows, A, false>(acc, input, weights, 0, kSteps, 0, 9, warp, lane,
                                                   item_ct1);
    rn::stage<kCt, Rows, A>(acc, output, p.bias + phase * kCt, warp, lane);
    /*
    DPCT1118:10: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:40: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();
    if constexpr (Ring) {
      constexpr int chunks = kCt / 8, ld = kCt + 8;
      for (int i = static_cast<int>(item_ct1.get_local_id(2)); i < G::kTH * rn::kTW * chunks;
           i += rn::kThreads) {
        const int q = i / chunks, c = (i % chunks) * 8;
        const int y = y0 + q / rn::kTW, x = x0 + q % rn::kTW;
        if (y >= p.oh || x >= p.ow) continue;
        const long pixel =
            static_cast<long>((2 * y + (phase >> 1)) & (kRingRows - 1)) * 2 * p.ow + 2 * x + (phase & 1);
        *reinterpret_cast<sycl::uint4*>(p.out + pixel * kCt + c) =
            *reinterpret_cast<const sycl::uint4*>(output + q * ld + c);
      }
    } else {
      rn::store<kCt, Rows, rn::Out::kPhase>(output, p, y0, x0, phase, 0, item_ct1);
    }
    /*
    DPCT1118:11: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:41: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    if (phase + 1 < first + Phases) item_ct1.barrier();  // réemploi du tampon de sortie
  }
}
template <int Rows, int Phases, rn::Acc A>
void conv_shuffle(rn::Params p, const sycl::nd_item<3> &item_ct1,
                                                     uint8_t *dpct_local) {
  auto shared = (unsigned char*)dpct_local;
  shuffle<Rows, Phases, A, false>(p, 0, reinterpret_cast<sycl::half*>(shared), item_ct1);
}

static void conv_shuffle_ring(rn::Params p, int first_y,
                                                                 const sycl::nd_item<3> &item_ct1,
                                                                 uint8_t *dpct_local) {
  auto shared = (unsigned char*)dpct_local;
  shuffle<1, 2, rn::Acc::kF16, true>(p, first_y, reinterpret_cast<sycl::half*>(shared), item_ct1);
}
}  // namespace kirari::gpu::cuda::gmfss_shuffle_reuse
