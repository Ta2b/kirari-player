#pragma once
// Deux convolutions du GridNet à la suite par bandes. La première écrit chaque ligne une seule
// fois dans un anneau, et la seconde relit ses halos. Les produits et arrondis RIFE restent les mêmes.
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <algorithm>

#include "gpu/cuda/backend/rife_native_kernels.dp.hpp"
#include <cmath>

namespace kirari::gpu::cuda::gmfss_grid_ring {
namespace rn = rife_native;
inline constexpr int kChannels = 64, kBandRows = 96, kRingRows = 128;
static_assert(kBandRows + 2 * rn::kWarps + 1 <= kRingRows && (kRingRows & (kRingRows - 1)) == 0);

template <int Rows, bool ReadRing, bool Ahead>
/*
DPCT1110:21: The total declared local variable size in device function conv_band exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void conv_band(rn::Params p, int first_y, const sycl::nd_item<3>& item_ct1, uint8_t* dpct_local) {
  auto shared = (unsigned char*)dpct_local;
  auto* s = reinterpret_cast<sycl::half*>(shared);
  constexpr int tile_height = Rows * rn::kWarps;
  constexpr int ring_mask = kRingRows - 1;
  const int warp = static_cast<int>(item_ct1.get_local_id(2)) / 32,
            lane = static_cast<int>(item_ct1.get_local_id(2)) % 32;
  const int y = first_y + static_cast<int>(item_ct1.get_group(1)) * tile_height;
  const int x = static_cast<int>(item_ct1.get_group(2)) * rn::kTW;
  constexpr auto acc_type = rn::Acc::kF16;
  rn::Frag<acc_type> acc[Rows * 2][kChannels / 8];
  if constexpr (ReadRing) {
    using G = rn::Geometry<3, 1, Rows>;
    const auto base = rn::smem_u32(s);
    constexpr int chunk = kChannels / 8, stride = kChannels + 8;
    for (int j = static_cast<int>(item_ct1.get_local_id(2)); j < G::kIR * G::kIC * chunk; j += rn::kThreads) {
      const int q = j / chunk, c = 8 * (j % chunk);
      const int sy = y + q / G::kIC - 1, sx = x + q % G::kIC - 1;
      const bool ok = sy >= 0 && sy < p.ih && sx >= 0 && sx < p.iw;
      const long at = static_cast<long>(sy & ring_mask) * p.iw + sx;
      const auto* from = ok ? p.in + at * p.in_ld + c : p.in;
      rn::cp_async16(base + static_cast<std::uint32_t>((q * stride + c) * 2), from, ok);
    }
    rn::cp_async_wait_all();
    /*
    DPCT1065:56: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();
#pragma unroll
    for (int f = 0; f < Rows * 2; ++f)
#pragma unroll
      for (int n = 0; n < kChannels / 8; ++n) acc[f][n].clear();
    rn::accumulate<kChannels, kChannels, 3, 1, Rows, acc_type, Ahead>(acc, s, p.w, 0, 4, 0, 9, warp, lane,
                                                                      item_ct1);
  } else {
    rn::conv_sums<kChannels, kChannels, 3, 1, Rows, rn::In::kNhwc, acc_type, Ahead>(acc, s, p, y, x, 0, 0,
                                                                                    warp, lane, item_ct1);
  }
  /*
  DPCT1065:54: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  rn::stage<kChannels, Rows, acc_type>(acc, s, p.bias, warp, lane);
  /*
  DPCT1065:55: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  if constexpr (!ReadRing) {
    constexpr int chunks = kChannels / 8, ld = kChannels + 8;
    for (int i = static_cast<int>(item_ct1.get_local_id(2)); i < tile_height * rn::kTW * chunks;
         i += rn::kThreads) {
      const int q = i / chunks, c = (i % chunks) * 8;
      const int yy = y + q / rn::kTW, xx = x + q % rn::kTW;
      if (yy >= p.oh || xx >= p.ow) continue;
      const sycl::uint4 v = *reinterpret_cast<const sycl::uint4*>(s + q * ld + c);
      const long pixel = static_cast<long>(yy) * p.ow + xx;
      const long ring_pixel = static_cast<long>(yy & ring_mask) * p.ow + xx;
      *reinterpret_cast<sycl::uint4*>(p.out + ring_pixel * p.out_ld + c) = rn::finish8(v, p, pixel, c);
    }
  } else {
    rn::store<kChannels, Rows, rn::Out::kNhwc>(s, p, y, x, 0, 0, item_ct1);
  }
}

using Band = void (*)(rn::Params, int, int, dpct::queue_ptr);

template <int Rows, bool ReadRing, bool Ahead>
void enqueue_band(rn::Params p, int first, int last, dpct::queue_ptr stream) {
  constexpr int tile = Rows * rn::kWarps;
  constexpr int smem = rn::smem_bytes(kChannels, kChannels, 3, 1, Rows);
  const dpct::dim3 grid((p.ow + rn::kTW - 1) / rn::kTW, (last - first + tile - 1) / tile, 1);
  p.oh = last;
  {
    dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

    stream->submit([&](sycl::handler& cgh) {
      sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(sycl::range<1>(smem), cgh);

      cgh.parallel_for(
          sycl::nd_range<3>(grid * sycl::range<3>(1, 1, rn::kThreads), sycl::range<3>(1, 1, rn::kThreads)),
          [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            conv_band<Rows, ReadRing, Ahead>(
                p, first, item_ct1, dpct_local_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
          });
    });
  }
}

template <bool ReadRing>
Band pick_band(int rows, bool ahead) {
  if (rows == 1) return ahead ? enqueue_band<1, ReadRing, true> : enqueue_band<1, ReadRing, false>;
  return ahead ? enqueue_band<2, ReadRing, true> : enqueue_band<2, ReadRing, false>;
}

inline void enqueue_residual(rn::Params first, rn::Params second, int first_rows, bool first_ahead,
                             int second_rows, bool second_ahead, dpct::queue_ptr stream) {
  const Band produce = pick_band<false>(first_rows, first_ahead);
  const Band consume = pick_band<true>(second_rows, second_ahead);
  const int tile = first_rows * rn::kWarps;
  int produced = 0;
  for (int y = 0; y < second.oh; y += kBandRows) {
    const int end = std::min(y + kBandRows, second.oh);
    // Le noyau suivant lit jusqu'à la ligne end. La tuile entière qui la contient est produite une fois.
    const int need = std::min(first.oh, (end + tile) / tile * tile);
    if (need > produced) produce(first, produced, need, stream);
    consume(second, y, end, stream);
    produced = need;
  }
}
}  // namespace kirari::gpu::cuda::gmfss_grid_ring
