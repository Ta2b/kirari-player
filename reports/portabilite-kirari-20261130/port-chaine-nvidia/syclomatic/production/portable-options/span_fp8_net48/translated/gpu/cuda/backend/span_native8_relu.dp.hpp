#pragma once
// Les 3×3 C48 et C64 avec ReLU du SPAN FP8 natif (c1/c2). Le K aplati de la convolution est
// celui du kFewChannels de CUTLASS. L'épilogue partage l'écriture E4M3 et FP16 du lecteur.
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <cstdint>
#include <vector>

#include "gpu/cuda/backend/span_fp8_kernels.dp.hpp"
#include "gpu/cuda/backend/span_native16_kernels.dp.hpp"

namespace kirari::gpu::cuda::span_native8 {

namespace sk = span_fp8_kernels;
namespace sn = span_native;
using Byte = std::uint8_t;
using U32 = std::uint32_t;
inline constexpr int kSW = sn::kTW + 2;

template <int C>
struct Tile {
  static_assert(C == 48 || C == 64);
  static constexpr int kK = 9 * C;
  static constexpr int kSteps = (kK + 31) / 32;
  static constexpr int kChunks = C / 16;
  // Les pixels successifs avancent d'un nombre impair de secteurs de 16 octets en mémoire partagée.
  static constexpr int kStride = C == 64 ? C + 16 : C;
};

// Les deux fragments B de chaque paire n8, mots de quatre E4M3 dans l'ordre des canaux.
template <int C>
std::vector<U32> pack(const std::vector<Byte>& weights) {
  constexpr int kSteps = Tile<C>::kSteps, kPairs = Tile<C>::kChunks, kK = Tile<C>::kK;
  std::vector<U32> out;
  out.reserve(kSteps * kPairs * 32 * 4);
  for (int step = 0; step < kSteps; ++step)
    for (int np = 0; np < kPairs; ++np)
      for (int lane = 0; lane < 32; ++lane)
        for (int tile = 0; tile < 2; ++tile) {
          const int n = 8 * (2 * np + tile) + lane / 4;
          for (int half = 0; half < 2; ++half) {
            const int k = step * 32 + half * 16 + 4 * (lane % 4);
            U32 word = 0;
            for (int i = 0; i < 4; ++i)
              if (k + i < kK) word |= U32{weights[n * kK + k + i]} << (8 * i);
            out.push_back(word);
          }
        }
  return out;
}

__dpct_inline__ void mma(sn::Frag<sn::Acc::kF16>& frag, const U32 (&a)[4], U32 b0, U32 b1) {
  /*
  DPCT1053:16: Migration of device assembly code is not supported.
  */
  asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
      : "+r"(frag.r[0]), "+r"(frag.r[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__dpct_inline__ void mma(sn::Frag<sn::Acc::kF32>& frag, const U32 (&a)[4], U32 b0, U32 b1) {
  /*
  DPCT1053:17: Migration of device assembly code is not supported.
  */
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(frag.r[0]), "+f"(frag.r[1]), "+f"(frag.r[2]), "+f"(frag.r[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__dpct_inline__ void add_stage(sn::Frag<sn::Acc::kF16>& sum, const sn::Frag<sn::Acc::kF16>& stage) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const sycl::half2 a = *reinterpret_cast<const sycl::half2*>(&sum.r[i]);
    const sycl::half2 b = *reinterpret_cast<const sycl::half2*>(&stage.r[i]);
    const sycl::half2 result = a + b;
    sum.r[i] = *reinterpret_cast<const U32*>(&result);
  }
}

__dpct_inline__ void add_stage(sn::Frag<sn::Acc::kF32>& sum, const sn::Frag<sn::Acc::kF32>& stage) {
#pragma unroll
  /*
  DPCT1013:51: The rounding mode could not be specified and the generated code may have different accuracy
  than the original code. Verify the correctness. SYCL math built-in function rounding mode is aligned with
  OpenCL C 1.2 standard.
  */
  for (int i = 0; i < 4; ++i) sum.r[i] = sum.r[i] + stage.r[i];
}

struct Params {
  const Byte* input;
  const sycl::uint4* packed;
  sk::KP epilogue;
  int height, width;
};

// Les quatre fragments A pour un MMA. La moitié au-delà de K a des poids nuls ; son adresse reste chargée.
template <int C, int MF>
__dpct_inline__ void load_a(U32 (&a)[MF][4], U32 tile, int row, int lane, int step,
                            const sycl::nd_item<3>& item_ct1) {
  const int half = step * 32 + (lane >> 4) * 16;
  const int k = half < Tile<C>::kK ? half : Tile<C>::kK - C;
  const int tap = k / C, c = k % C;
  const int from = row + (tap / 3) * kSW + tap % 3;
#pragma unroll
  for (int f = 0; f < MF; ++f)
    sn::ldmatrix4(a[f],
                  tile + static_cast<U32>((from + (f >> 1) * kSW + 16 * (f & 1)) * Tile<C>::kStride + c),
                  item_ct1);
}

template <int C, int MF, bool Pair, sn::Acc A>
/*
DPCT1110:18: The total declared local variable size in device function mma_group exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void mma_group(sn::Frag<A> (&sum)[MF][C / 8], U32 tile, const sycl::uint4* weights, int row,
                               int lane, int step, const sycl::nd_item<3>& item_ct1) {
  constexpr int kPairs = Tile<C>::kChunks;
  U32 a0[MF][4], a1[MF][4];
  load_a<C, MF>(a0, tile, row, lane, step, item_ct1);
  if constexpr (Pair) load_a<C, MF>(a1, tile, row, lane, step + 1, item_ct1);
#pragma unroll
  for (int np = 0; np < kPairs; ++np) {
    const auto* w = weights + (step * kPairs + np) * 32 + lane;
    /*
    DPCT1098:52: The '*' expression is used instead of the __ldg call. These two expressions do not provide
    the exact same functionality. Check the generated code for potential precision and/or performance issues.
    */
    const sycl::uint4 b0 = *w;
    sycl::uint4 b1{};
    /*
    DPCT1098:53: The '*' expression is used instead of the __ldg call. These two expressions do not provide
    the exact same functionality. Check the generated code for potential precision and/or performance issues.
    */
    if constexpr (Pair) b1 = *(w + kPairs * 32);
#pragma unroll
    for (int f = 0; f < MF; ++f) {
      sn::Frag<A> left, right;
      left.clear();
      right.clear();
      mma(left, a0[f], b0.x(), b0.y());
      mma(right, a0[f], b0.z(), b0.w());
      if constexpr (Pair) {
        mma(left, a1[f], b1.x(), b1.y());
        mma(right, a1[f], b1.z(), b1.w());
      }
      add_stage(sum[f][2 * np], left);
      add_stage(sum[f][2 * np + 1], right);
    }
  }
}

template <int C, sn::Acc A>
/*
DPCT1110:19: The total declared local variable size in device function store_gate exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void store_gate(const Params& p, const sn::Frag<A> (&sum)[C / 8], const sycl::half* w1s,
                                int y, int x, int lane, bool& overflow, const sycl::nd_item<3>& item_ct1) {
  constexpr int kNT = C / 8, kKS = C / 16, kLd = C + 8;
  const int g = lane >> 2, t = lane & 3;
  const long r0 = static_cast<long>(y) * p.width + x, r1 = r0 + 8;
  const bool in0 = y < p.height && x < p.width, in1 = y < p.height && x + 8 < p.width;
  const auto& tp = p.epilogue;
  float v[kNT][4];
#pragma unroll
  for (int n = 0; n < kNT; ++n) {
    const int c = n * 8 + 2 * t;
    /*
    DPCT1098:54: The '*' expression is used instead of the __ldg call. These two expressions do not provide
    the exact same functionality. Check the generated code for potential precision and/or performance issues.
    */
    const sycl::float2 bias = *(tp.bias + c);
    /*
    DPCT1098:55: The '*' expression is used instead of the __ldg call. These two expressions do not provide
    the exact same functionality. Check the generated code for potential precision and/or performance issues.
    */
    const sycl::float2 scale = *(tp.alpha_col + c);
    const sycl::float2 a = sn::sums(sum[n], 0, overflow);
    const sycl::float2 b = sn::sums(sum[n], 1, overflow);
    v[n][0] = sycl::fma((float)(a.x()), (float)(scale.x()), (float)(bias.x()));
    v[n][1] = sycl::fma((float)(a.y()), (float)(scale.y()), (float)(bias.y()));
    v[n][2] = sycl::fma((float)(b.x()), (float)(scale.x()), (float)(bias.x()));
    v[n][3] = sycl::fma((float)(b.y()), (float)(scale.y()), (float)(bias.y()));
  }
  U32 operands[kKS][4];
#pragma unroll
  for (int ks = 0; ks < kKS; ++ks) {
    operands[ks][0] = sk::pack_half2(v[2 * ks][0], v[2 * ks][1]);
    operands[ks][1] = sk::pack_half2(v[2 * ks][2], v[2 * ks][3]);
    operands[ks][2] = sk::pack_half2(v[2 * ks + 1][0], v[2 * ks + 1][1]);
    operands[ks][3] = sk::pack_half2(v[2 * ks + 1][2], v[2 * ks + 1][3]);
  }
#pragma unroll
  for (int n = 0; n < kNT; ++n) {
    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ks = 0; ks < kKS; ++ks) {
      const sycl::half* wp = w1s + (n * 8 + g) * kLd + ks * 16 + 2 * t;
      sk::mma_f16(d, operands[ks], *reinterpret_cast<const U32*>(wp), *reinterpret_cast<const U32*>(wp + 8),
                  item_ct1);
    }
    const int c = n * 8 + 2 * t;
    /*
    DPCT1098:56: The '*' expression is used instead of the __ldg call. These two expressions do not provide
    the exact same functionality. Check the generated code for potential precision and/or performance issues.
    */
    const sycl::float2 b = *(tp.b1 + c);
    if (in0) {
      const sycl::float2 s = sk::skip_value<false>(sk::load_skip<false>(tp.skip, r0, C, c), tp.skip_scale);
      sk::store_pair<false>(tp, C, r0, c, (v[n][0] + s.x()) * sk::tanh_approx(d[0] + b.x()),
                            (v[n][1] + s.y()) * sk::tanh_approx(d[1] + b.y()));
    }
    if (in1) {
      const sycl::float2 s = sk::skip_value<false>(sk::load_skip<false>(tp.skip, r1, C, c), tp.skip_scale);
      sk::store_pair<false>(tp, C, r1, c, (v[n][2] + s.x()) * sk::tanh_approx(d[2] + b.x()),
                            (v[n][3] + s.y()) * sk::tanh_approx(d[3] + b.y()));
    }
  }
}

template <int C, sn::Acc A, bool Gate = false>
/*
DPCT1110:20: The total declared local variable size in device function conv exceeds 128 bytes and may cause
high register pressure. Consult with your hardware vendor to find the total register size available and adjust
the code, or use smaller sub-group size to avoid high register pressure.
*/
void conv(Params p, const sycl::nd_item<3>& item_ct1, Byte* tile, sycl::half* w1s) {
  static_assert(!Gate || (C == 48 && A == sn::Acc::kF32));
  constexpr int kChunks = Tile<C>::kChunks, kStride = Tile<C>::kStride;
  constexpr int kRows = Gate ? 1 : sn::kRows;
  constexpr int kTileRows = sn::kWarps * kRows, kMF = kRows * 2, kPixels = (kTileRows + 2) * kSW;

  const int tid = static_cast<int>(item_ct1.get_local_id(2)), warp = tid >> 5, lane = tid & 31;
  const int y0 = static_cast<int>(item_ct1.get_group(1)) * kTileRows,
            x0 = static_cast<int>(item_ct1.get_group(2)) * sn::kTW;
  const U32 base = sn::smem_u32(tile);
  for (int i = tid; i < kPixels * kChunks; i += sn::kThreads) {
    const int pixel = i / kChunks, chunk = i % kChunks;
    const int y = y0 - 1 + pixel / kSW, x = x0 - 1 + pixel % kSW;
    const bool valid = y >= 0 && y < p.height && x >= 0 && x < p.width;
    const auto* from = valid ? p.input + (static_cast<long>(y) * p.width + x) * C + chunk * 16 : p.input;
    sn::cp_async16(base + static_cast<U32>(pixel * kStride + chunk * 16), from, valid);
  }
  constexpr int kLd = C + 8;

  if constexpr (Gate) sk::load_w1<C, kLd, sn::kThreads>(w1s, p.epilogue.w1, item_ct1);
  sn::cp_async_wait_all();
  /*
  DPCT1065:59: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();

  sn::Frag<A> sum[kMF][C / 8];
#pragma unroll
  for (int f = 0; f < kMF; ++f)
#pragma unroll
    for (int n = 0; n < C / 8; ++n) sum[f][n].clear();
  const int row = warp * kRows * kSW + (lane & 15);
  // CUTLASS TK64 verse le temporaire au premier MMA de chaque tuile K, et au dernier MMA du calcul.
  // Les groupes sont [0], [1,2], …, [dernier pas], avec addition au type de l'accumulateur.
  mma_group<C, kMF, false>(sum, base, p.packed, row, lane, 0, item_ct1);
#pragma unroll 1
  for (int step = 1; step + 1 < Tile<C>::kSteps; step += 2)
    mma_group<C, kMF, true>(sum, base, p.packed, row, lane, step, item_ct1);
  mma_group<C, kMF, false>(sum, base, p.packed, row, lane, Tile<C>::kSteps - 1, item_ct1);
  bool overflow = false;
  if constexpr (Gate) {
#pragma unroll
    for (int f = 0; f < kMF; ++f)
      store_gate<C>(p, sum[f], w1s, y0 + warp * kRows + (f >> 1), x0 + 16 * (f & 1) + (lane >> 2), lane,
                    overflow, item_ct1);
  } else {
#pragma unroll
    for (int n = 0; n < C / 8; ++n) {
      const int c = n * 8 + 2 * (lane & 3);
      /*
      DPCT1098:57: The '*' expression is used instead of the __ldg call. These two expressions do not provide
      the exact same functionality. Check the generated code for potential precision and/or performance
      issues.
      */
      const sycl::float2 b = *(p.epilogue.bias + c);
      /*
      DPCT1098:58: The '*' expression is used instead of the __ldg call. These two expressions do not provide
      the exact same functionality. Check the generated code for potential precision and/or performance
      issues.
      */
      const sycl::float2 s = *(p.epilogue.alpha_col + c);
#pragma unroll
      for (int f = 0; f < kMF; ++f) {
        const int y = y0 + warp * kRows + (f >> 1);
        const int x0f = x0 + 16 * (f & 1) + (lane >> 2);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const sycl::float2 v = sn::sums(sum[f][n], h, overflow);
          const int x = x0f + 8 * h;
          if (y < p.height && x < p.width)
            sk::store_pair<false>(p.epilogue, C, static_cast<long>(y) * p.width + x, c,
                                  sycl::fmax(sycl::fma((float)(v.x()), (float)(s.x()), (float)(b.x())), 0.F),
                                  sycl::fmax(sycl::fma((float)(v.y()), (float)(s.y()), (float)(b.y())), 0.F));
        }
      }
    }
  }
  if constexpr (A == sn::Acc::kF16) sk::note_overflow(p.epilogue, overflow);
}

template <int Channels>
void launch_relu(dpct::queue_ptr stream, const Params& p, bool f16) {
  const dpct::dim3 grid(static_cast<unsigned>((p.width + sn::kTW - 1) / sn::kTW),
                        static_cast<unsigned>((p.height + sn::kTH - 1) / sn::kTH));
  if (f16)
    {
        dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

        stream->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<Byte, 1> tile_acc_ct1(sycl::range<1>(kPixels * kStride), cgh);
            sycl::local_accessor<sycl::half, 1> w1s_acc_ct1(
                sycl::range<1>(dpct_placeholder /*Fix the type mannually*/ ? Channels * kLd : 1), cgh);

            cgh.parallel_for(sycl::nd_range<3>(grid * sycl::range<3>(1, 1, sn::kThreads),
                                               sycl::range<3>(1, 1, sn::kThreads)),
                             [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                                 conv<Channels, sn::Acc::kF16>(
                                     p, item_ct1,
                                     tile_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get(),
                                     w1s_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                             });
        });
    } else {
        dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

        stream->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<Byte, 1> tile_acc_ct1(sycl::range<1>(kPixels * kStride), cgh);
            sycl::local_accessor<sycl::half, 1> w1s_acc_ct1(
                sycl::range<1>(dpct_placeholder /*Fix the type mannually*/ ? Channels * kLd : 1), cgh);

            cgh.parallel_for(sycl::nd_range<3>(grid * sycl::range<3>(1, 1, sn::kThreads),
                                               sycl::range<3>(1, 1, sn::kThreads)),
                             [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                                 conv<Channels, sn::Acc::kF32>(
                                     p, item_ct1,
                                     tile_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get(),
                                     w1s_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                             });
        });
    }
}

// Une ligne par warp pour tenir l'attention 1×1 et les sommes f32 sans débordement de registres.
template <int Channels>
void launch_gate(dpct::queue_ptr stream, const Params& p) {
  const dpct::dim3 grid(static_cast<unsigned>((p.width + sn::kTW - 1) / sn::kTW),
                        static_cast<unsigned>((p.height + sn::kWarps - 1) / sn::kWarps));
    {
        dpct::has_capability_or_fail(stream->get_device(), {sycl::aspect::fp16});

        stream->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<Byte, 1> tile_acc_ct1(sycl::range<1>(kPixels * kStride), cgh);
            sycl::local_accessor<sycl::half, 1> w1s_acc_ct1(sycl::range<1>(true ? Channels * kLd : 1), cgh);

            cgh.parallel_for(sycl::nd_range<3>(grid * sycl::range<3>(1, 1, sn::kThreads),
                                               sycl::range<3>(1, 1, sn::kThreads)),
                             [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                                 conv<Channels, sn::Acc::kF32, true>(
                                     p, item_ct1,
                                     tile_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get(),
                                     w1s_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
                             });
        });
    }
}

}  // namespace kirari::gpu::cuda::span_native8
