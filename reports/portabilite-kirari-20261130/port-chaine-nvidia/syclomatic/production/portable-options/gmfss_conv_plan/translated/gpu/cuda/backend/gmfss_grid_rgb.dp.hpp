#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "gpu/cuda/backend/gmfss_shuffle_reuse.dp.hpp"
#include "gpu/cuda/backend/rife_native_kernels.dp.hpp"

namespace kirari::gpu::cuda::gmfss_grid_rgb {
namespace rn = rife_native;

__dpct_inline__ sycl::half clamp_half(sycl::half x) {
  return sycl::vec<float, 1>(
             sycl::fmin(
                 sycl::fmax(sycl::vec<sycl::half, 1>(x).convert<float, sycl::rounding_mode::automatic>()[0],
                            0.F),
                 1.F))
      .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
}

template <int Kc, int Rows, rn::Acc A>
__dpct_inline__ void ring_sums(rn::Frag<A> (&acc)[Rows * 2][2], sycl::half* input, rn::Params p, int y0,
                               int x0, int warp, int lane, const sycl::nd_item<3>& item_ct1) {
  using G = rn::Geometry<3, 1, Rows>;
  constexpr int chunks = Kc / 8, ld = Kc + 8;
  constexpr int mask = gmfss_shuffle_reuse::kRingRows - 1;
#pragma unroll
  for (int f = 0; f < Rows * 2; ++f)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) acc[f][nt].clear();
#pragma unroll 1
  for (int q = 0; q < 64 / Kc; ++q) {
    /*
    DPCT1118:14: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:43: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    if (q > 0) item_ct1.barrier();
    const auto base = rn::smem_u32(input);
    for (int i = static_cast<int>(item_ct1.get_local_id(2)); i < G::kIR * G::kIC * chunks;
         i += rn::kThreads) {
      const int pixel = i / chunks, c = (i % chunks) * 8;
      const int y = y0 - 1 + pixel / G::kIC, x = x0 - 1 + pixel % G::kIC;
      const bool ok = y >= 0 && y < p.ih && x >= 0 && x < p.iw;
      const long at = static_cast<long>(y & mask) * p.iw + x;
      const sycl::half* ptr = ok ? p.in + at * p.in_ld + q * Kc + c : p.in;
      rn::cp_async16(base + static_cast<std::uint32_t>((pixel * ld + c) * 2), ptr, ok);
    }
    rn::cp_async_wait_all();
    /*
    DPCT1118:13: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:42: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();
    rn::accumulate<Kc, 16, 3, 1, Rows, A>(acc, input, p.w, q, 4, 0, 9, warp, lane, item_ct1);
  }
}

// Conv_last 64→3. Le paquet CT=16 reste commun, mais le second fragment ne
// contribue pas à l'image. La somme et l'arrondi précédant la saturation
// suivent les mêmes instructions que pour conv_kernel puis unpack_image.
template <int Kc, int Rows, rn::Acc A, bool Ring>
/*
DPCT1110:15: The total declared local variable size in device function rgb exceeds 128 bytes and may cause
high register pressure. Consult with your hardware vendor to find the total register size available and adjust
the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void rgb(rn::Params p, int first_y, int last_y, sycl::half* input,
                         const sycl::nd_item<3>& item_ct1) {
  const int warp = static_cast<int>(item_ct1.get_local_id(2)) / 32,
            lane = static_cast<int>(item_ct1.get_local_id(2)) % 32;
  const int y0 = first_y + static_cast<int>(item_ct1.get_group(1)) * rn::kWarps * Rows;
  const int x0 = static_cast<int>(item_ct1.get_group(2)) * rn::kTW;
  rn::Frag<A> acc[Rows * 2][2];
  if constexpr (Ring)
    ring_sums<Kc, Rows, A>(acc, input, p, y0, x0, warp, lane, item_ct1);
  else
    rn::conv_sums<Kc, 16, 3, 1, Rows, rn::In::kNhwc, A, false>(acc, input, p, y0, x0, 0, 0, warp, lane,
                                                               item_ct1);

  const int channel = 2 * (lane % 4);
  if (channel >= 3) return;
  /*
  DPCT1098:44: The '*' expression is used instead of the __ldg call. These two expressions do not provide the
  exact same functionality. Check the generated code for potential precision and/or performance issues.
  */
  const float b0 = *(p.bias + channel);
  /*
  DPCT1098:45: The '*' expression is used instead of the __ldg call. These two expressions do not provide the
  exact same functionality. Check the generated code for potential precision and/or performance issues.
  */
  const float b1 = channel == 0 ? *(p.bias + 1) : 0.F;
  const long plane = static_cast<long>(p.oh) * p.ow;
#pragma unroll
  for (int f = 0; f < Rows * 2; ++f) {
    const int y = y0 + warp * Rows + f / 2;
    const int x = x0 + 16 * (f % 2) + lane / 4;
    if (y >= last_y) continue;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int px = x + 8 * h;
      if (px >= p.ow) continue;
      const sycl::float2 v = acc[f][0].pair(h);
      const auto rounded = rn::to_half2(v.x() + b0, v.y() + b1);
      const long i = static_cast<long>(y) * p.ow + px;
      p.out[channel * plane + i] = clamp_half(rounded[0]);
      if (channel == 0) p.out[plane + i] = clamp_half(rounded[1]);
    }
  }
}

template <int Kc, int Rows, rn::Acc A>
void conv_rgb(rn::Params p, const sycl::nd_item<3> &item_ct1,
                                                 uint8_t *dpct_local) {
  auto shared = (unsigned char*)dpct_local;
  rgb<Kc, Rows, A, false>(p, 0, p.oh, reinterpret_cast<sycl::half*>(shared), item_ct1);
}

template <int Kc>
void conv_rgb_ring(rn::Params p, int first_y, int last_y,
                                                      const sycl::nd_item<3> &item_ct1, uint8_t *dpct_local) {
  auto shared = (unsigned char*)dpct_local;
  rgb<Kc, 2, rn::Acc::kF32, true>(p, first_y, last_y, reinterpret_cast<sycl::half*>(shared), item_ct1);
}
}  // namespace kirari::gpu::cuda::gmfss_grid_rgb
