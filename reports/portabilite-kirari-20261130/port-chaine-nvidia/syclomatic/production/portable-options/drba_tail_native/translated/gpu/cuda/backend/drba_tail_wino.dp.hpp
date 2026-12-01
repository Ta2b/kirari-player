#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "gpu/cuda/backend/rife_native_plan.h"

namespace kirari::gpu::cuda::drba_tail_wino {
namespace rn = kirari::gpu::cuda::rife_native;

__dpct_inline__ std::uint32_t transform(std::uint32_t a, std::uint32_t b, bool add) {
  const auto x = *reinterpret_cast<const sycl::half2*>(&a);
  const auto y = *reinterpret_cast<const sycl::half2*>(&b);
  const sycl::half2 result = add ? x + y : x - y;
  return *reinterpret_cast<const std::uint32_t*>(&result);
}

template <int C, int W, int Slice>
struct Tile {
  static constexpr int kHeight = 2, kIn = C + 8, kOut = Slice + 8, kHaloW = W + 2;
  static constexpr int kHalo = (kHeight + 2) * kHaloW;
  static constexpr int kGroup = 32, kThreads = (Slice / kGroup) * 32;
  static constexpr int kBytes = kHalo * kIn * sizeof(sycl::half);
  static_assert(kBytes <= 48 * 1024 && kHalo * kIn >= kHeight * W * kOut);
};

template <class T, int C, int W>
__dpct_inline__ void load(sycl::half* s, rn::Params p, int x0, int y0, int tid,
                          const sycl::nd_item<3>& item_ct1) {
  const auto raw = rn::smem_u32(s);
  for (int i = tid; i < T::kHalo * (C / 8); i += T::kThreads) {
    const int pixel = i / (C / 8), c = (i % (C / 8)) * 8;
    const int x = x0 + pixel % T::kHaloW - 1, y = y0 + pixel / T::kHaloW - 1;
    const bool valid = x >= 0 && x < p.iw && y >= 0 && y < p.ih;
    const auto* from = valid ? p.in + (static_cast<long>(y) * p.iw + x) * p.in_ld + c : p.in;
    rn::cp_async16(raw + static_cast<std::uint32_t>((pixel * T::kIn + c) * 2), from, valid);
  }
  rn::cp_async_wait_all();
  /*
  DPCT1065:24: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  if (p.in_slope == 1.F) return;
  for (int i = tid; i < T::kHalo * (C / 8); i += T::kThreads) {
    const int pixel = i / (C / 8), c = (i % (C / 8)) * 8;
    auto* v = reinterpret_cast<sycl::half2*>(s + pixel * T::kIn + c);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const sycl::float2 f = v[j].template convert<float, sycl::rounding_mode::automatic>();
      v[j] = sycl::float2(f.x() < 0.F ? f.x() * p.in_slope : f.x(), f.y() < 0.F ? f.y() * p.in_slope : f.y())
                 .convert<sycl::half, sycl::rounding_mode::rte>();
    }
  }
  /*
  DPCT1065:25: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
}

template <int C, int W, int Slice>
/*
DPCT1110:10: The total declared local variable size in device function conv exceeds 128 bytes and may cause
high register pressure. Consult with your hardware vendor to find the total register size available and adjust
the code, or use smaller sub-group size to avoid high register pressure.
*/
void conv(rn::Params p, const float* beta, const sycl::nd_item<3>& item_ct1, uint8_t* dpct_local) {
  using T = Tile<C, W, Slice>;
  auto raw = (unsigned char*)dpct_local;
  auto* s = reinterpret_cast<sycl::half*>(raw);
  const int tid = static_cast<int>(item_ct1.get_local_id(2)), warp = tid / 32, lane = tid % 32;
  const int x0 = static_cast<int>(item_ct1.get_group(2)) * W,
            y0 = static_cast<int>(item_ct1.get_group(1)) * T::kHeight;
  const int channel0 = static_cast<int>(item_ct1.get_group(0)) * Slice;
  load<T, C, W>(s, p, x0, y0, tid, item_ct1);
  constexpr int kCols = W / 16, kInner = C / 16, kTiles = T::kGroup / 8;
  const int local_y = (warp / (Slice / T::kGroup)) * 2, local_c = (warp % (Slice / T::kGroup)) * T::kGroup;
  const int n = channel0 + local_c;
  rn::Frag<rn::Acc::kF16> acc[kCols][4][kTiles];
#pragma unroll
  for (int f = 0; f < kCols; ++f)
#pragma unroll
    for (int b = 0; b < 4; ++b)
#pragma unroll
      for (int k = 0; k < kTiles; ++k) acc[f][b][k].clear();
  const auto base =
      rn::smem_u32(s) +
      static_cast<std::uint32_t>(((local_y * T::kHaloW + (lane & 15)) * T::kIn + (lane >> 4) * 8) * 2);
#pragma unroll 1
  for (int dx = 0; dx < 3; ++dx) {
#pragma unroll 1
    for (int step = 0; step < kInner; ++step) {
      std::uint32_t a[kCols][4][4];
#pragma unroll
      for (int f = 0; f < kCols; ++f)
#pragma unroll
        for (int r = 0; r < 4; ++r)
          rn::ldmatrix4(
              a[f][r],
              base + static_cast<std::uint32_t>(((r * T::kHaloW + dx + 16 * f) * T::kIn + step * 16) * 2),
              item_ct1);
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        constexpr int kStart[4]{0, 1, 2, 1}, kEnd[4]{2, 2, 1, 3};
        std::uint32_t values[kCols][4];
#pragma unroll
        for (int f = 0; f < kCols; ++f)
#pragma unroll
          for (int k = 0; k < 4; ++k) values[f][k] = transform(a[f][kStart[v]][k], a[f][kEnd[v]][k], v == 1);
        const auto* weights = p.w + ((((4 * dx + v) * kInner + step) * kInner) + n / 16) * 32 + lane;
#pragma unroll
        for (int k = 0; k < kTiles / 2; ++k) {
          /*
          DPCT1098:26: The '*' expression is used instead of the __ldg call. These two expressions do not
          provide the exact same functionality. Check the generated code for potential precision and/or
          performance issues.
          */
          const sycl::uint4 b = *(weights + k * 32);
#pragma unroll
          for (int f = 0; f < kCols; ++f) {
            acc[f][v][2 * k].mma(values[f], b.x(), b.y(), item_ct1);
            acc[f][v][2 * k + 1].mma(values[f], b.z(), b.w(), item_ct1);
          }
        }
      }
    }
  }

  /*
  DPCT1065:29: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int k = 0; k < kTiles; ++k) {
    const int ch = local_c + k * 8 + 2 * t;
    /*
    DPCT1098:27: The '*' expression is used instead of the __ldg call. These two expressions do not provide
    the exact same functionality. Check the generated code for potential precision and/or performance issues.
    */
    const sycl::float2 bias = *(p.bias + channel0 + ch);
#pragma unroll
    for (int f = 0; f < kCols; ++f)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int x = g + 8 * h + 16 * f, at = (local_y * W + x) * T::kOut + ch;
        const auto a = acc[f][0][k].pair(h), b = acc[f][1][k].pair(h);
        const auto c = acc[f][2][k].pair(h), d = acc[f][3][k].pair(h);
        *reinterpret_cast<sycl::half2*>(s + at) =
            rn::to_half2(a.x() + b.x() + c.x() + bias.x(), a.y() + b.y() + c.y() + bias.y());
        *reinterpret_cast<sycl::half2*>(s + at + W * T::kOut) =
            rn::to_half2(b.x() - c.x() - d.x() + bias.x(), b.y() - c.y() - d.y() + bias.y());
      }
  }
  /*
  DPCT1065:30: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  for (int i = tid; i < T::kHeight * W * (Slice / 8); i += T::kThreads) {
    const int px = i / (Slice / 8), c = (i % (Slice / 8)) * 8;
    const int x = x0 + px % W, y = y0 + px / W;
    if (x >= p.ow || y >= p.oh) continue;
    const long pixel = static_cast<long>(y) * p.ow + x;
    sycl::uint4 v = *reinterpret_cast<const sycl::uint4*>(s + px * T::kOut + c);
    if (beta != nullptr) {
      auto values = reinterpret_cast<sycl::half2*>(&v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        /*
        DPCT1098:28: The '*' expression is used instead of the __ldg call. These two expressions do not
        provide the exact same functionality. Check the generated code for potential precision and/or
        performance issues.
        */
        const auto b = *(beta + channel0 + c + 2 * j);
        const auto r = values[j].template convert<float, sycl::rounding_mode::automatic>();
        values[j] = rn::to_half2(r.x() * b.x(), r.y() * b.y());
      }
    }
    *reinterpret_cast<sycl::uint4*>(p.out + pixel * p.out_ld + channel0 + c) =
        rn::finish8(v, p, pixel, channel0 + c);
  }
}

template <int C, int W, int Slice>
void launch(dpct::dim3 grid, int smem, dpct::queue_ptr stream, const rn::Params& p, const float* beta) {
  using T = Tile<C, W, Slice>;
  /*
  DPCT1049:11: The work-group size passed to the SYCL kernel may exceed the limit. To get the device limit,
  query info::device::max_work_group_size. Adjust the work-group size if needed.
  */
  {
    dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

    stream->submit([&](sycl::handler& cgh) {
      sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(sycl::range<1>(smem), cgh);

      cgh.parallel_for(
          sycl::nd_range<3>(grid * sycl::range<3>(1, 1, T::kThreads), sycl::range<3>(1, 1, T::kThreads)),
          [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            conv<C, W, Slice>(p, beta, item_ct1,
                              dpct_local_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
          });
    });
  }
}

inline std::vector<std::uint32_t> pack(const rn::Dense& dense) {
  constexpr double matrix[4][3]{{1, 0, 0}, {.5, .5, .5}, {.5, -.5, .5}, {0, 0, 1}};
  rn::Dense transformed{.cout = dense.cout, .taps = 12, .cin = dense.cin, .w = {}, .bias = {}};
  transformed.w.resize(transformed.cout * transformed.taps * transformed.cin);
  for (int o = 0; o < dense.cout; ++o)
    for (int dx = 0; dx < 3; ++dx)
      for (int p = 0; p < 4; ++p)
        for (int c = 0; c < dense.cin; ++c) {
          double value = 0;
          for (int dy = 0; dy < 3; ++dy)
            value += matrix[p][dy] * sycl::vec<sycl::half, 1>(dense.w[(o * 9 + dy * 3 + dx) * dense.cin + c])
                                         .convert<float, sycl::rounding_mode::automatic>()[0];
          transformed.w[(o * 12 + 4 * dx + p) * dense.cin + c] =
              sycl::vec<float, 1>(static_cast<float>(value))
                  .convert<sycl::half, sycl::rounding_mode::rte>()[0];
        }
  return rn::packed_weights(transformed, dense.cout);
}
}  // namespace kirari::gpu::cuda::drba_tail_wino
