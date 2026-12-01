#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "gpu/cuda/backend/span_native_conv.dp.hpp"

namespace kirari::gpu::cuda::span_native {

// Première source de conv_cat. Les quatre mots du fragment A sont chargés selon le même ordre
// m16k16 que gate les assemble en registres. La mémoire partagée garde la sortie Half de la porte.
template <int C>
/*
DPCT1110:14: The total declared local variable size in device function cat_first_source exceeds 128 bytes and
may cause high register pressure. Consult with your hardware vendor to find the total register size available
and adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void cat_first_source(Frag<Acc::kF16> (&acc)[kMF][C / 8], const Params& cat, int ty0, int tx0,
                                      int warp, int lane, const sycl::nd_item<3>& item_ct1) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int kc = 0; kc < C / 16; ++kc) {
    sycl::uint4 weights[C / 16];
#pragma unroll
    /*
    DPCT1098:56: The '*' expression is used instead of the __ldg call. These two expressions do not provide
    the exact same functionality. Check the generated code for potential precision and/or performance issues.
    */
    for (int np = 0; np < C / 16; ++np) weights[np] = *(cat.w + (kc * (C / 16) + np) * 32 + lane);
#pragma unroll
    for (int f = 0; f < kMF; ++f) {
      const int y = ty0 + warp * kRows + (f >> 1);
      const int x = tx0 + 16 * (f & 1) + g;
      const int ch = kc * 16 + 2 * t;
      std::uint32_t a[4] = {};
      // S0 est aussi la sortie finale de cat. Les lectures de la tuile précèdent les écritures et
      // restent sur les charges globales ordinaires, puisque le tampon est modifié par le noyau.
      if (y < cat.fh && x < cat.fw) {
        const sycl::half* p = cat.in[0] + (static_cast<long>(y) * cat.fw + x) * C + ch;
        a[0] = *reinterpret_cast<const std::uint32_t*>(p);
        a[2] = *reinterpret_cast<const std::uint32_t*>(p + 8);
      }
      if (y < cat.fh && x + 8 < cat.fw) {
        const sycl::half* p = cat.in[0] + (static_cast<long>(y) * cat.fw + x + 8) * C + ch;
        a[1] = *reinterpret_cast<const std::uint32_t*>(p);
        a[3] = *reinterpret_cast<const std::uint32_t*>(p + 8);
      }
#pragma unroll
      for (int np = 0; np < C / 16; ++np) {
        acc[f][2 * np].mma(a, weights[np].x(), weights[np].y(), item_ct1);
        acc[f][2 * np + 1].mma(a, weights[np].z(), weights[np].w(), item_ct1);
      }
    }
  }
}

// Dernière 3×3 et porte, puis la 1×1 conv_cat. La sortie de la porte est sa deuxième source et ne
// quitte pas la mémoire partagée. Le reste du calcul est dans l'ordre de conv_kernel.
template <int C, bool Shared = false>
/*
DPCT1110:17: The total declared local variable size in device function gate_cat_kernel exceeds 128 bytes and
may cause high register pressure. Consult with your hardware vendor to find the total register size available
and adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void gate_cat_kernel(Params last, Params cat, const sycl::nd_item<3>& item_ct1, uint8_t* dpct_local) {
  auto smem_raw = (unsigned char*)dpct_local;
  auto* s = reinterpret_cast<sycl::half*>(smem_raw);
  const int warp = static_cast<int>(item_ct1.get_local_id(2)) >> 5,
            lane = static_cast<int>(item_ct1.get_local_id(2)) & 31;
  const int y = cat.y0 + static_cast<int>(item_ct1.get_group(1)) * kTH,
            x = static_cast<int>(item_ct1.get_group(2)) * kTW;
  {
    Frag<Acc::kF16> acc[kMF][C / 8];
#pragma unroll
    for (auto& row : acc)
#pragma unroll
      for (auto& fragment : row) fragment.clear();
    load_nhwc<C, 1, Shared>(s, last.in[0], C, last.fh, last.fw, y, x, item_ct1);
    cp_async_wait_all();
    /*
    DPCT1065:59: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();
    if constexpr (Shared) {
      constexpr int kTileBytes = (kTH + 2) * (kTW + 2) * Tile<C, true>::kPitch * 16;
      accumulate_shared<C, C, 9, Acc::kF16>(acc, s, last.w, smem_u32(s) + kTileBytes, 0, warp, lane,
                                            item_ct1);
    } else {
      accumulate<C, C, 9, Acc::kF16>(acc, s, last.w, 0, warp, lane, item_ct1);
    }
    /*
    DPCT1065:60: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();
    bool hit = false;
    gate_tile<C, Acc::kF16>(acc, s, last, y, x, warp, lane, hit, item_ct1);
  }
  /*
  DPCT1065:57: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();

  Frag<Acc::kF16> acc[kMF][C / 8];
#pragma unroll
  for (auto& row : acc)
#pragma unroll
    for (auto& fragment : row) fragment.clear();
  cat_first_source<C>(acc, cat, y, x, warp, lane, item_ct1);
  accumulate<C, C, 1, Acc::kF16>(acc, s, cat.w, C / 16, warp, lane, item_ct1);
  for (int i = 2; i < 4; ++i) {
    /*
    DPCT1118:15: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:61: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();
    const sycl::half* from = i == 2 ? cat.in[2] : cat.in[3];
    load_nhwc<C, 0>(s, from, C, cat.fh, cat.fw, y, x, item_ct1);
    cp_async_wait_all();
    /*
    DPCT1118:16: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:62: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();
    accumulate<C, C, 1, Acc::kF16>(acc, s, cat.w, i * (C / 16), warp, lane, item_ct1);
  }
  /*
  DPCT1065:58: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  finish<C, Mode::kPlain, false, Acc::kF16>(acc, s, cat, y, x, warp, lane, item_ct1);
}

}  // namespace kirari::gpu::cuda::span_native
