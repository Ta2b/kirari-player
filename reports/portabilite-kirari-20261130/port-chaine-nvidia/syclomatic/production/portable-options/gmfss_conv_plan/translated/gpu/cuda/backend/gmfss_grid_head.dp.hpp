#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "gpu/cuda/backend/rife_native_kernels.dp.hpp"
#include "gpu/cuda/backend/rife_native_plan.h"

namespace kirari::gpu::cuda::gmfss_grid_head {
namespace rn = rife_native;
struct Images {
  const sycl::half* a;
  const sycl::half* middle;
  const sycl::half* b;
};
using Launch = void (*)(dpct::dim3, int, dpct::queue_ptr, const rn::Params&, Images);

__dpct_inline__ std::uint32_t activated_pair(sycl::half lo, sycl::half hi, float slope) {
  sycl::half2 pair = sycl::half2(lo, hi);
  if (slope != 1.F) {
    const sycl::float2 values = pair.template convert<float, sycl::rounding_mode::automatic>();
    pair = sycl::float2(values.x() < 0.F ? values.x() * slope : values.x(),
                        values.y() < 0.F ? values.y() * slope : values.y())
               .convert<sycl::half, sycl::rounding_mode::rte>();
  }
  return static_cast<std::uint32_t>(sycl::bit_cast<unsigned short, sycl::half>(pair[0])) |
         (static_cast<std::uint32_t>(sycl::bit_cast<unsigned short, sycl::half>(pair[1])) << 16U);
}

// Les neuf plans entrent dans la même tuile de 16 canaux que le chemin pack_head, PReLU inclus.
// Le poids rangé, l'ordre des MMA et l'épilogue sont ceux de la convolution ordinaire.
template <int CT, int Rows, rn::Acc A>
/*
DPCT1110:20: The total declared local variable size in device function conv_planes exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void conv_planes(rn::Params p, Images images, const sycl::nd_item<3>& item_ct1, uint8_t* dpct_local) {
  constexpr int kInput = 16, kPad = kInput + 8;
  using G = rn::Geometry<3, 1, Rows>;
  auto bytes = (unsigned char*)dpct_local;
  auto* shared = reinterpret_cast<sycl::half*>(bytes);
  const int top = static_cast<int>(item_ct1.get_group(1)) * G::kTH;
  const int left = static_cast<int>(item_ct1.get_group(2)) * rn::kTW;
  const long plane = static_cast<long>(p.iw) * p.ih;
  const sycl::half zero = sycl::bit_cast<sycl::half, unsigned short>(0);
  for (int i = static_cast<int>(item_ct1.get_local_id(2)); i < G::kIR * G::kIC; i += rn::kThreads) {
    const int y = top + i / G::kIC - 1;
    const int x = left + i % G::kIC - 1;
    auto* out = reinterpret_cast<sycl::uint4*>(shared + i * kPad);
    if (y < 0 || y >= p.ih || x < 0 || x >= p.iw) {
      out[0] = out[1] = sycl::uint4(0, 0, 0, 0);
      continue;
    }
    const long at = static_cast<long>(y) * p.iw + x;
    const auto* a = images.a + at;
    const auto* mid = images.middle + at;
    const auto* b = images.b + at;
    const float slope = p.in_slope;
    out[0] =
        sycl::uint4(activated_pair(a[0], a[plane], slope), activated_pair(a[2 * plane], mid[0], slope),
                    activated_pair(mid[plane], mid[2 * plane], slope), activated_pair(b[0], b[plane], slope));
    out[1] = sycl::uint4(activated_pair(b[2 * plane], zero, slope), 0, 0, 0);
  }
  /*
  DPCT1065:51: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  const int z = static_cast<int>(item_ct1.get_group(0));
  const int warp = static_cast<int>(item_ct1.get_local_id(2)) / 32,
            lane = static_cast<int>(item_ct1.get_local_id(2)) % 32;
  constexpr int weight_stride = 9 * (CT / 16) * 32;
  rn::Frag<A> sums[Rows * 2][CT / 8];
#pragma unroll
  for (int f = 0; f < Rows * 2; ++f)
#pragma unroll
    for (int n = 0; n < CT / 8; ++n) sums[f][n].clear();
  rn::accumulate<kInput, CT, 3, 1, Rows, A>(sums, shared, p.w + z * weight_stride, 0, 1, 0, 9, warp, lane,
                                            item_ct1);
  /*
  DPCT1065:52: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  rn::stage<CT, Rows, A>(sums, shared, p.bias + z * CT, warp, lane);
  /*
  DPCT1065:53: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  rn::store<CT, Rows, rn::Out::kNhwc>(shared, p, top, left, 0, z * CT, item_ct1);
}

template <int CT, int Rows, rn::Acc A>
void launch(dpct::dim3 grid, int bytes, dpct::queue_ptr stream, const rn::Params& p, Images images) {
  dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

  stream->submit([&](sycl::handler& cgh) {
    sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(sycl::range<1>(bytes), cgh);

    cgh.parallel_for(
        sycl::nd_range<3>(grid * sycl::range<3>(1, 1, rn::kThreads), sycl::range<3>(1, 1, rn::kThreads)),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
          conv_planes<CT, Rows, A>(p, images, item_ct1,
                                   dpct_local_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
        });
  });
}

inline Launch pick(const rn::Config& config, RifeNativeSums sums) {
  if (config.kc != 16 || config.ksplit != 1 || config.ahead || config.bands != 0) return nullptr;
  if (sums == RifeNativeSums::kF16) {
    if (config.ct == 32 && config.rows == 1) return launch<32, 1, rn::Acc::kF16>;
    if (config.ct == 64 && config.rows == 1) return launch<64, 1, rn::Acc::kF16>;
    if (config.ct == 64 && config.rows == 2) return launch<64, 2, rn::Acc::kF16>;
  }
  if (sums == RifeNativeSums::kF32 && config.ct == 32 && config.rows == 2)
    return launch<32, 2, rn::Acc::kF32>;
  return nullptr;
}

}  // namespace kirari::gpu::cuda::gmfss_grid_head
