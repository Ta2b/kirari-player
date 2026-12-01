// Winograd F(2,3) sur les lignes des 3×3 du SPAN FP16 C48 et C64. Chaque paire requiert quatre produits de
// matrices par prise horizontale, au lieu de six. Les deux couches ReLU conservent leurs biais et c3
// applique la 1×1, le résidu et tanh dans la même tuile. L'ordre des sommes diffère du chemin direct.
#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "gpu/cuda/backend/span_native_conv.dp.hpp"
#include "gpu/cuda/backend/span_native_vertical_cat.dp.hpp"
#include <cmath>

namespace kirari::gpu::cuda::span_native::vertical {

inline constexpr int kWidth = 32, kHeight = 4;
inline constexpr int kRawWidth = kWidth + 2, kPoints = 4;
static_assert(kWidth == kTW && kTH % kHeight == 0);

template <int Channels>
inline constexpr int kStride = Channels + 8;

template <int Channels>
inline constexpr int kWorkers = Channels == 48 ? 192 : 128;

template <int Channels>
inline constexpr int kShared =
    /*
    DPCT1083:35: The size of local memory in the migrated code may be different from the original code. Check
    that the allocated memory size in the migrated code is correct.
    */
    (Channels == 48 ? (kHeight / 2) * kPoints : kHeight + 2) * kRawWidth * kStride<Channels> *
    sizeof(sycl::half);

__dpct_inline__ std::uint32_t transform_word(std::uint32_t a, std::uint32_t b, bool add) {
  sycl::half2 ah, bh;
  *reinterpret_cast<std::uint32_t*>(&ah) = a;
  *reinterpret_cast<std::uint32_t*>(&bh) = b;
  const sycl::half2 result = add ? ah + bh : ah - bh;
  return *reinterpret_cast<const std::uint32_t*>(&result);
}

__dpct_inline__ float fixed(float x) {
  return sycl::isfinite(x) ? x : sycl::isnan(x) ? 0.F : sycl::fmax(-65504.F, sycl::fmin(65504.F, x));
}

template <bool Packed>
__dpct_inline__ sycl::float2 fixed_pair(const Frag<Acc::kF16>& fragment, int h) {
  if constexpr (Packed) {
    const auto& v = reinterpret_cast<const sycl::half2&>(fragment.r[h]);
    // Les NaN donnent +0, les infinis sont bornés et les zéros signés sont conservés.
    const unsigned ordered = dpct::compare_mask(v, v, std::equal_to<>());
    const auto clipped = sycl::half2(
        sycl::fmin(
            sycl::half2(
                sycl::fmax(v.x(), sycl::float2(-65504.F).convert<sycl::half, sycl::rounding_mode::rte>().x()),
                sycl::fmax(v.y(), sycl::float2(-65504.F).convert<sycl::half, sycl::rounding_mode::rte>().y()))
                .x(),
            sycl::float2(65504.F).convert<sycl::half, sycl::rounding_mode::rte>().x()),
        sycl::fmin(
            sycl::half2(
                sycl::fmax(v.x(), sycl::float2(-65504.F).convert<sycl::half, sycl::rounding_mode::rte>().x()),
                sycl::fmax(v.y(), sycl::float2(-65504.F).convert<sycl::half, sycl::rounding_mode::rte>().y()))
                .y(),
            sycl::float2(65504.F).convert<sycl::half, sycl::rounding_mode::rte>().y()));
    return unpack_half2(reinterpret_cast<const unsigned&>(clipped) & ordered);
  } else {
    const auto v = fragment.pair(h);
    return sycl::float2(fixed(v.x()), fixed(v.y()));
  }
}

template <int C, bool Packed>
/*
DPCT1110:28: The total declared local variable size in device function vertical_gate exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void vertical_gate(sycl::half* s, Params p, int x0, int y0, int warp, int lane,
                                   const sycl::nd_item<3>& item_ct1) {
  constexpr int kKC = C / 16, kChunks = C / 8;
  constexpr auto em = Acc::kF16;
  // La moitié haute de l'ancien halo stocke les poids de la porte après les sorties 3×3.
  const auto weight_s = smem_u32(s + kWidth * kHeight * kStride<C>);
  const int g = lane >> 2, t = lane & 3;
  constexpr int kColumns = kWidth / 16;
  const int first = C == 48 ? warp : warp * kColumns;
  const int end = C == 48 ? kHeight * kColumns : first + kColumns;
  constexpr int kStep = C == 48 ? kWorkers<C> / 32 : 1;
  for (int fragment = first; fragment < end; fragment += kStep) {
    const int row = fragment / kColumns, column = fragment % kColumns * 16;
    const int old_y = y0 + row;
    const int q0 = row * kWidth + column + g;
    std::uint32_t a[kKC][4];
    sycl::float2 cached[kChunks][2];
#pragma unroll
    for (int kc = 0; kc < kKC; ++kc)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int ch = kc * 16 + j * 8 + 2 * t;
        /*
        DPCT1098:76: The '*' expression is used instead of the __ldg call. These two expressions do not
        provide the exact same functionality. Check the generated code for potential precision and/or
        performance issues.
        */
        const sycl::float2 bias = *(p.bias + ch);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const auto v = (*reinterpret_cast<const sycl::half2*>(s + (q0 + 8 * h) * kStride<C> + ch))
                             .template convert<float, sycl::rounding_mode::automatic>();
          const sycl::float2 vb = sycl::float2(v.x() + bias.x(), v.y() + bias.y());
          cached[2 * kc + j][h] = vb;
          a[kc][2 * j + h] = pack_half2(vb.x(), vb.y());
        }
      }
    sycl::group_barrier(item_ct1.get_sub_group());
#pragma unroll
    for (int np = 0; np < kKC; ++np) {
      Frag<em> d[2];
      d[0].clear();
      d[1].clear();
#pragma unroll
      for (int kc = 0; kc < kKC; ++kc) {
        const sycl::uint4 b = lds128(weight_s + static_cast<unsigned>(((kc * kKC + np) * 32 + lane) * 16));
        d[0].mma(a[kc], b.x(), b.y(), item_ct1);
        d[1].mma(a[kc], b.z(), b.w(), item_ct1);
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int channel = np * 16 + j * 8 + 2 * t;
        /*
        DPCT1098:77: The '*' expression is used instead of the __ldg call. These two expressions do not
        provide the exact same functionality. Check the generated code for potential precision and/or
        performance issues.
        */
        const sycl::float2 b1 = *(p.b1 + channel);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int old_x = x0 + column + g + 8 * h;
          const sycl::float2 x = (old_x < p.fw && old_y < p.fh)
                                     ? (*reinterpret_cast<const sycl::half2*>(
                                            p.skip + (static_cast<long>(old_y) * p.fw + old_x) * C + channel))
                                           .template convert<float, sycl::rounding_mode::automatic>()
                                     : sycl::float2(0.F, 0.F);
          const auto sums = fixed_pair<Packed>(d[j], h), v = cached[2 * np + j][h];
          *reinterpret_cast<sycl::half2*>(s + (q0 + 8 * h) * kStride<C> + channel) =
              to_half2((v.x() + x.x()) * tanh_approx(sums.x() + b1.x()),
                       (v.y() + x.y()) * tanh_approx(sums.y() + b1.y()));
        }
      }
    }
  }
}

template <int C>
__dpct_inline__ void load_halo(std::uint32_t shared, const Params& p, int x0, int y0, int tid) {
  for (int i = tid; i < (kHeight + 2) * kRawWidth * (C / 8); i += kWorkers<C>) {
    const int pixel = i / (C / 8), c = (i % (C / 8)) * 8;
    const int x = x0 + pixel % kRawWidth - 1, y = y0 + pixel / kRawWidth - 1;
    const bool valid = x >= 0 && x < p.fw && y >= 0 && y < p.fh;
    const auto* from = valid ? p.in[0] + (static_cast<long>(y) * p.fw + x) * C + c : p.in[0];
    cp_async16(shared + static_cast<std::uint32_t>((pixel * kStride<C> + c) * 2), from, valid);
  }
  cp_async_wait_all();
}

__dpct_inline__ sycl::uint4 transform_segment(sycl::uint4 a, sycl::uint4 b, bool add) {
  return sycl::uint4(transform_word(a.x(), b.x(), add), transform_word(a.y(), b.y(), add),
                     transform_word(a.z(), b.z(), add), transform_word(a.w(), b.w(), add));
}

// Écrit une fois V pour chaque pixel et paire de lignes, avant de partager V entre
// les trois prises horizontales et tous les warps de canaux de sortie.
template <int C>
/*
DPCT1110:29: The total declared local variable size in device function prepare_input exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void prepare_input(sycl::half* shared, const Params& p, int x0, int y0, int tid) {
  constexpr int kChunks = C / 8;
  for (int i = tid; i < kRawWidth * kChunks; i += kWorkers<C>) {
    const int xp = i / kChunks, c = (i % kChunks) * 8;
    const int x = x0 + xp - 1;
    const auto read = [&](int y) -> sycl::uint4 {
      if (x < 0 || x >= p.fw || y < 0 || y >= p.fh) return {};
      /*
      DPCT1098:78: The '*' expression is used instead of the __ldg call. These two expressions do not provide
      the exact same functionality. Check the generated code for potential precision and/or performance
      issues.
      */
      return *(p.in[0] + (static_cast<long>(y) * p.fw + x) * C + c);
    };
    const sycl::uint4 d0 = read(y0 - 1), d1 = read(y0);
    const sycl::uint4 d2 = read(y0 + 1), d3 = read(y0 + 2);
    const sycl::uint4 d4 = read(y0 + 3), d5 = read(y0 + 4);
    auto* out = shared + xp * kStride<C> + c;
    constexpr int kPlane = kRawWidth * kStride<C>;
    *reinterpret_cast<sycl::uint4*>(out + 0 * kPlane) = transform_segment(d0, d2, false);
    *reinterpret_cast<sycl::uint4*>(out + 1 * kPlane) = transform_segment(d1, d2, true);
    *reinterpret_cast<sycl::uint4*>(out + 2 * kPlane) = transform_segment(d2, d1, false);
    *reinterpret_cast<sycl::uint4*>(out + 3 * kPlane) = transform_segment(d1, d3, false);
    *reinterpret_cast<sycl::uint4*>(out + 4 * kPlane) = transform_segment(d2, d4, false);
    *reinterpret_cast<sycl::uint4*>(out + 5 * kPlane) = transform_segment(d3, d4, true);
    *reinterpret_cast<sycl::uint4*>(out + 6 * kPlane) = transform_segment(d4, d3, false);
    *reinterpret_cast<sycl::uint4*>(out + 7 * kPlane) = transform_segment(d3, d5, false);
  }
}

template <int C>
__dpct_inline__ void store_output(const sycl::half* s, const Params& p, int x0, int y0, int tid) {
  const int end = row_end(p);
  for (int i = tid; i < kHeight * kWidth * (C / 8); i += kWorkers<C>) {
    const int px = i / (C / 8), c = (i % (C / 8)) * 8;
    const int x = x0 + px % kWidth, y = y0 + px / kWidth;
    if (x < p.fw && y >= p.y0 && y < end)
      *reinterpret_cast<sycl::uint4*>(p.out + (static_cast<long>(y) * p.fw + x) * C + c) =
          *reinterpret_cast<const sycl::uint4*>(s + px * kStride<C> + c);
  }
}

// Transformée inverse des sommes et préparation des poids de la porte dans le halo libéré.
template <int C, bool Gate, bool Packed, int ChannelTiles>
__dpct_inline__ void store_transform(sycl::half* s, const Params& p,
                                     const Frag<Acc::kF16> (&acc)[2][kPoints][ChannelTiles], int tid,
                                     int lane, int local_y, int channel) {
  if constexpr (Gate) {
    const auto base_w = smem_u32(s + kWidth * kHeight * kStride<C>);
    for (int k = tid; k < C * C / 8; k += kWorkers<C>)
      cp_async16(base_w + static_cast<unsigned>(16 * k), p.w1 + k, true);
    cp_async_wait_all();
  }
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int n = 0; n < ChannelTiles; ++n) {
    const int c = channel + n * 8 + 2 * t;
    /*
    DPCT1098:79: The '*' expression is used instead of the __ldg call. These two expressions do not provide
    the exact same functionality. Check the generated code for potential precision and/or performance issues.
    */
    const sycl::float2 bias = *(p.bias + c);
#pragma unroll
    for (int f = 0; f < 2; ++f)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int x = g + 8 * h + 16 * f, at = (local_y * kWidth + x) * kStride<C> + c;
        const auto a = fixed_pair<Packed>(acc[f][0][n], h), b = fixed_pair<Packed>(acc[f][1][n], h);
        const auto d = fixed_pair<Packed>(acc[f][2][n], h), e = fixed_pair<Packed>(acc[f][3][n], h);
        const auto put = [&](int index, float lo, float hi) {
          const auto narrowed = to_half2(lo, hi);
          if constexpr (Gate)
            *reinterpret_cast<sycl::half2*>(s + index) = narrowed;
          else {
            const auto v = narrowed.template convert<float, sycl::rounding_mode::automatic>();
            *reinterpret_cast<sycl::half2*>(s + index) =
                to_half2(sycl::fmax(0.F, v.x() + bias.x()), sycl::fmax(0.F, v.y() + bias.y()));
          }
        };
        put(at, a.x() + b.x() + d.x(), a.y() + b.y() + d.y());
        put(at + kWidth * kStride<C>, b.x() - d.x() - e.x(), b.y() - d.y() - e.y());
      }
  }
}

template <int C, bool Gate, bool Packed, bool Cat>
__dpct_inline__ void finish_tile(sycl::half* s, const Params& p, const Params& cat, int x0, int y0, int tid,
                                 int warp, int lane, const sycl::nd_item<3>& item_ct1) {
  if constexpr (Gate) {
    vertical_gate<C, Packed>(s, p, x0, y0, warp, lane, item_ct1);
    /*
    DPCT1065:80: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();
  }
  if constexpr (Cat) {
    fused_cat<C>(s, cat, x0, y0, warp, lane, item_ct1);
    /*
    DPCT1065:81: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();
    store_output<C>(s, cat, x0, y0, tid);
  } else {
    store_output<C>(s, p, x0, y0, tid);
  }
}

// Une transformée F(2,3) par paire de lignes. L'axe horizontal garde les trois prises directes.
// Deux warps en C64 et trois en C48 partagent les canaux de sortie d'une paire. V reste dans les registres
// à 64 canaux. À 48 canaux, le calcul partagé de V évite de le refaire à chaque prise horizontale.
// Le masque reste celui des tuiles 32 × 8 de SPAN, deux rangées de blocs ici.
template <int C, bool Gate, bool Flat, bool Cat>
/*
DPCT1110:31: The total declared local variable size in device function convolution_tile exceeds 128 bytes and
may cause high register pressure. Consult with your hardware vendor to find the total register size available
and adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void convolution_tile(Params p, Params cat, const sycl::nd_item<3>& item_ct1,
                                      uint8_t* dpct_local) {
  static_assert(C == 48 || C == 64);
  constexpr bool Prepared = C == 48;
  constexpr bool Packed = C == 48 || Flat;
  static_assert((kWidth * kHeight * kStride<C> + C * C) * sizeof(sycl::half) <= kShared<C>);
  auto raw = (unsigned char*)dpct_local;
  auto* s = reinterpret_cast<sycl::half*>(raw);
  const auto shared = smem_u32(s);
  const int tid = static_cast<int>(item_ct1.get_local_id(2)), warp = tid >> 5, lane = tid & 31;
  const int x0 = static_cast<int>(item_ct1.get_group(2)) * kWidth;
  // Aligner la tuile pour qu'elle ne franchisse jamais une frontière de masque ni une paire.
  const int y0 = (p.y0 & ~(kHeight - 1)) + static_cast<int>(item_ct1.get_group(1)) * kHeight;
  if (p.mask != nullptr) {
    const unsigned row = static_cast<unsigned>(y0 / kTH);
    const unsigned tile = row * item_ct1.get_group_range(2) + item_ct1.get_group(2);
    /*
    DPCT1098:82: The '*' expression is used instead of the __ldg call. These two expressions do not provide
    the exact same functionality. Check the generated code for potential precision and/or performance issues.
    */
    if (((*(p.mask + (tile >> 5U)) >> (tile & 31U)) & 1U) == 0U) return;
  }
  if constexpr (Prepared)
    prepare_input<C>(s, p, x0, y0, tid);
  else
    load_halo<C>(shared, p, x0, y0, tid);
  /*
  DPCT1065:84: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  constexpr int kGroups = C == 48 ? 3 : 2;
  constexpr int kInner = C / 16, kGroup = C / kGroups;
  const int local_y = (warp / kGroups) * 2, channel = (warp % kGroups) * kGroup;
  Frag<Acc::kF16> acc[2][kPoints][kGroup / 8];
#pragma unroll
  for (int f = 0; f < 2; ++f)
#pragma unroll
    for (int a = 0; a < kPoints; ++a)
#pragma unroll
      for (int n = 0; n < kGroup / 8; ++n) acc[f][a][n].clear();
  const unsigned base =
      shared +
      static_cast<unsigned>(
          (((Prepared ? 2 * local_y : local_y) * kRawWidth + (lane & 15)) * kStride<C> + (lane >> 4) * 8) *
          2);
  /*
  DPCT1110:30: The total declared local variable size in device function operator() exceeds 128 bytes and may
  cause high register pressure. Consult with your hardware vendor to find the total register size available
  and adjust the code, or use smaller sub-group size to avoid high register pressure.
  */
  const auto accumulate = [&](int dx, int step, const sycl::nd_item<3>& item_ct1) {
    std::uint32_t a[2][4][4];
    if constexpr (!Prepared) {
#pragma unroll
      for (int f = 0; f < 2; ++f)
#pragma unroll
        for (int r = 0; r < 4; ++r)
          ldmatrix4(
              a[f][r],
              base + static_cast<std::uint32_t>(((r * kRawWidth + dx + 16 * f) * kStride<C> + step * 16) * 2),
              item_ct1);
    }
#pragma unroll
    for (int point = 0; point < kPoints; ++point) {
      constexpr int kStart[4]{0, 1, 2, 1}, kEnd[4]{2, 2, 1, 3};
      std::uint32_t v[2][4];
      if constexpr (Prepared) {
#pragma unroll
        for (int f = 0; f < 2; ++f)
          ldmatrix4(v[f],
                    base + static_cast<std::uint32_t>(
                               ((point * kRawWidth + dx + 16 * f) * kStride<C> + step * 16) * 2),
                    item_ct1);
      } else {
#pragma unroll
        for (int f = 0; f < 2; ++f)
#pragma unroll
          for (int n = 0; n < 4; ++n)
            v[f][n] = transform_word(a[f][kStart[point]][n], a[f][kEnd[point]][n], point == 1);
      }
      const auto* weights =
          p.w + ((((dx * kPoints + point) * kInner + step) * kInner) + channel / 16) * 32 + lane;
#pragma unroll
      for (int tile = 0; tile < kGroup / 16; ++tile) {
        /*
        DPCT1098:83: The '*' expression is used instead of the __ldg call. These two expressions do not
        provide the exact same functionality. Check the generated code for potential precision and/or
        performance issues.
        */
        const sycl::uint4 w = *(weights + tile * 32);
#pragma unroll
        for (int f = 0; f < 2; ++f) {
          acc[f][point][2 * tile].mma(v[f], w.x(), w.y(), item_ct1);
          acc[f][point][2 * tile + 1].mma(v[f], w.z(), w.w(), item_ct1);
        }
      }
    }
  };
  if constexpr (Flat) {
#pragma unroll 3
    for (int stage = 0; stage < 3 * kInner; ++stage) accumulate(stage / kInner, stage % kInner, item_ct1);
  } else {
#pragma unroll 1
    for (int dx = 0; dx < 3; ++dx) {
#pragma unroll 1
      for (int step = 0; step < kInner; ++step) accumulate(dx, step, item_ct1);
    }
  }
  /*
  DPCT1065:85: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  store_transform<C, Gate, Packed>(s, p, acc, tid, lane, local_y, channel);
  /*
  DPCT1065:86: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  finish_tile<C, Gate, Packed, Cat>(s, p, cat, x0, y0, tid, warp, lane, item_ct1);
}

template <int C, bool Gate, bool Flat = false>
void convolution(Params p, const sycl::nd_item<3> &item_ct1,
                                                   uint8_t *dpct_local) {
  convolution_tile<C, Gate, Flat, false>(p, {}, item_ct1, dpct_local);
}

template <int C>
void gate_cat(Params gate, Params cat, const sycl::nd_item<3> &item_ct1,
                                                uint8_t *dpct_local) {
  static_assert(C == 64);
  convolution_tile<C, true, true, true>(gate, cat, item_ct1, dpct_local);
}

template <int C>
inline std::vector<std::uint32_t> pack(const std::uint16_t* w) {
  // G transforme les trois lignes de coefficients en quatre rangées, par prise horizontale.
  constexpr double g[4][3]{{1, 0, 0}, {.5, .5, .5}, {.5, -.5, .5}, {0, 0, 1}};
  std::vector<std::uint16_t> data(C * 3 * kPoints * C);
  for (int o = 0; o < C; ++o)
    for (int dx = 0; dx < 3; ++dx)
      for (int p = 0; p < kPoints; ++p)
        for (int c = 0; c < C; ++c) {
          double sum = 0.;
          for (int ry = 0; ry < 3; ++ry)
            sum += g[p][ry] * sycl::vec<sycl::half, 1>(sycl::bit_cast<sycl::half, unsigned short>(
                                                           w[(o * 9 + ry * 3 + dx) * C + c]))
                                  .convert<float, sycl::rounding_mode::automatic>()[0];
          data[((o * 3 + dx) * kPoints + p) * C + c] = sycl::bit_cast<unsigned short, sycl::half>(
              sycl::vec<float, 1>(float(sum)).convert<sycl::half, sycl::rounding_mode::rte>()[0]);
        }
  return span_native::pack(data.data(), C, 3 * kPoints, C);
}
}  // namespace kirari::gpu::cuda::span_native::vertical
