#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

#include "prepare/gmfss_pair_grid.h"

namespace kirari::gpu::cuda::gmfss_metric {

struct MotionPlanes {
  sycl::half* metric[2][3];  // le troisième plan de motion{k}_{l}
};

// La métrique du côté side au pixel (y, x) : tanh arrondi en FP16, puis × 10 arrondi, comme Tanh et Mul de la
// paire en FP16.
__dpct_inline__ float metric_at(const sycl::half* m, int w, int y, int x, int side) {
  const sycl::half t =
      sycl::vec<float, 1>(sycl::tanh(sycl::vec<sycl::half, 1>(m[(static_cast<long>(y) * w + x) * 8 + side])
                                         .convert<float, sycl::rounding_mode::automatic>()[0]))
          .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
  return sycl::vec<sycl::half, 1>(
             sycl::vec<float, 1>(
                 sycl::vec<sycl::half, 1>(t).convert<float, sycl::rounding_mode::automatic>()[0] *
                 prepare::kGmfssMetricScale)
                 .convert<sycl::half, sycl::rounding_mode::automatic>()[0])
      .convert<float, sycl::rounding_mode::automatic>()[0];
}

// Un fil possède la même abscisse dans quatre lignes. Chaque Tanh et ses deux arrondis
// sont faits une fois, et le voisin à droite fournit l'autre colonne via un échange de registre.
template <bool Complete>
void metric_motion(const sycl::half* m, int h, int w, MotionPlanes out) {
  auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int x =
      static_cast<int>(item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2));
  const int y = 4 * static_cast<int>(item_ct1.get_group(1));
  unsigned active = 0xffffffffU;
  if constexpr (!Complete) active = sycl::reduce_over_group(
      sycl::ext::oneapi::this_work_item::get_sub_group(),
      (0xffffffffU & (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group().get_local_linear_id())) &&
              x < w
          ? (0x1 << sycl::ext::oneapi::this_work_item::get_sub_group().get_local_linear_id())
          : 0,
      sycl::ext::oneapi::plus<>());
  if (x >= w) return;  // au chemin complet, la largeur est un multiple du warp
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    float column[4];
    float right[4];
#pragma unroll
    for (int row = 0; row < 4; ++row) {
      if (Complete || y + row < h) {
        column[row] = metric_at(m, w, y + row, x, side);
        out.metric[side][0][static_cast<long>(y + row) * w + x] =
            sycl::vec<float, 1>(column[row]).convert<sycl::half, sycl::rounding_mode::automatic>()[0];
      } else {
        column[row] = 0.F;
      }
      /*
      DPCT1023:8: The SYCL sub-group does not support mask options for dpct::shift_sub_group_left. You can
      specify "--use-experimental-features=masked-sub-group-operation" to use the experimental helper function
      to migrate __shfl_down_sync.
      */
      right[row] =
          dpct::shift_sub_group_left(sycl::ext::oneapi::this_work_item::get_sub_group(), column[row], 1);
    }
    if ((x & 1) == 0 && (Complete || x + 1 < w)) {
      const long i = static_cast<long>(y / 2) * (w / 2) + x / 2;
      if (Complete || y + 1 < h) {
        const float top = column[0] + right[0] + column[1] + right[1];
        out.metric[side][1][i] =
            sycl::vec<float, 1>(0.25F * top).convert<sycl::half, sycl::rounding_mode::automatic>()[0];
      }
      if (Complete || y + 3 < h) {
        const float bottom = column[2] + right[2] + column[3] + right[3];
        out.metric[side][1][i + w / 2] =
            sycl::vec<float, 1>(0.25F * bottom).convert<sycl::half, sycl::rounding_mode::automatic>()[0];
      }
    }
    if ((x & 3) == 1 && (Complete || (x + 2 < w && y + 3 < h))) {
      const float middle = column[1] + right[1] + column[2] + right[2];
      out.metric[side][2][static_cast<long>(y / 4) * (w / 4) + x / 4] =
          sycl::vec<float, 1>(0.25F * middle).convert<sycl::half, sycl::rounding_mode::automatic>()[0];
    }
  }
}

inline dpct::err0 launch_metric_motion(dpct::queue_ptr stream, const sycl::half* logits, int h, int w,
                                       MotionPlanes planes) {
  if (h <= 0 || w <= 0) return 1;
  constexpr unsigned threads = 128;
  const dpct::dim3 grid((static_cast<unsigned>(w) + threads - 1) / threads,
                        (static_cast<unsigned>(h) + 3U) / 4U);
  if (h % 4 == 0 && w % 32 == 0)
  {
    dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

    stream->parallel_for(
        sycl::nd_range<3>(grid * sycl::range<3>(1, 1, threads), sycl::range<3>(1, 1, threads)),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
          metric_motion<true>(logits, h, w, planes);
        });
  } else {
    dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

    stream->parallel_for(
        sycl::nd_range<3>(grid * sycl::range<3>(1, 1, threads), sycl::range<3>(1, 1, threads)),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
          metric_motion<false>(logits, h, w, planes);
        });
  }
  /*
  DPCT1010:21: SYCL uses exceptions to report errors and does not use the error codes. The cudaGetLastError
  function call was replaced with 0. You need to rewrite this code.
  */
  return 0;
}

}  // namespace kirari::gpu::cuda::gmfss_metric
