#pragma once
// La convolution des noyaux natifs du SPAN (docs/span-native16.md) : conv_kernel, sur les aides de
// span_native16_kernels.cuh, et sa boucle à poids partagés (accumulate_shared, « Poids partagés »).
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "gpu/cuda/backend/span_native16_kernels.dp.hpp"

namespace kirari::gpu::cuda::span_native {

// accumulate, poids partagés : les poids d'un pas k (weight_stage_bytes) arrivent une fois par bloc dans la
// mémoire partagée (wbuf : deux pas, celui qu'on lit et celui qui arrive) au lieu d'une fois par warp depuis
// le L2, où quatre warps relisaient 74 Ko par tuile à 64 canaux ; une barrière par pas. La tuile est rangée
// selon Tile<Cin, true>. Mêmes sommes dans le même ordre : sortie identique au bit près.
template <int Cin, int Cout, int Taps, Acc A>
/*
DPCT1110:9: The total declared local variable size in device function accumulate_shared exceeds 128 bytes and
may cause high register pressure. Consult with your hardware vendor to find the total register size available
and adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void accumulate_shared(Frag<A> (&acc)[kMF][Cout / 8], const sycl::half* s,
                                       const sycl::uint4* w, std::uint32_t wbuf, int ks0, int warp, int lane,
                                       const sycl::nd_item<3>& item_ct1) {
  using T = Tile<Cin, true>;
  constexpr int kHalo = Taps == 9 ? 1 : 0, kSW = kTW + 2 * kHalo;
  constexpr int kKC = Cin / 16, kNP = Cout / 16, kKS = Taps * kKC, kStage = kNP * 32;  // uint4 par pas
  static_assert(kStage <= kThreads, "un uint4 des poids d'un pas par fil au plus");
  const std::uint32_t tile = smem_u32(s);
  // Le pas ks des poids vers sa place (ks % 2) : un uint4 par fil.
  const bool stager = static_cast<int>(item_ct1.get_local_id(2)) < kStage;
  const std::uint32_t to = wbuf + static_cast<std::uint32_t>(item_ct1.get_local_id(2)) * 16;
  const sycl::uint4* from = w + static_cast<long>(ks0) * kStage + item_ct1.get_local_id(2);
  if (stager) cp_async16(to, from, true);
  // ldmatrix.x4 : la lane l donne la ligne l % 16 du fragment, demi-K l / 16.
  const int row = warp * kRows * kSW + (lane & 15), half = lane >> 4;
#pragma unroll 1
  for (int tap = 0; tap < Taps; ++tap) {
    const int dy = tap / 3, dx = tap - dy * 3;
    int pixel[kMF];
#pragma unroll
    for (int f = 0; f < kMF; ++f) pixel[f] = row + ((f >> 1) + dy) * kSW + 16 * (f & 1) + dx;
#pragma unroll
    for (int kc = 0; kc < kKC; ++kc) {
      const int ks = tap * kKC + kc;
      cp_async_wait_all();
      /*
      DPCT1118:10: SYCL group functions and algorithms must be encountered in converged control flow. You may
      need to adjust the code.
      */
      /*
      DPCT1065:49: Consider replacing sycl::nd_item::barrier() with
      sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
      access to global memory.
      */
      item_ct1.barrier();  // le pas ks est là ; plus personne ne lit le pas ks - 1, sa place est libre
      if (stager && ks + 1 < kKS)
        cp_async16(to + static_cast<std::uint32_t>(((ks + 1) & 1) * kStage * 16), from + (ks + 1) * kStage,
                   true);
      sycl::uint4 b[kNP];
#pragma unroll
      for (int np = 0; np < kNP; ++np)
        b[np] = lds128(wbuf + static_cast<std::uint32_t>(((ks & 1) * kStage + np * 32 + lane) * 16));
      std::uint32_t a[kMF][4];
#pragma unroll
      for (int f = 0; f < kMF; ++f)
        ldmatrix4(a[f], tile + static_cast<std::uint32_t>(T::at(pixel[f], 2 * kc + half)), item_ct1);
#pragma unroll
      for (int f = 0; f < kMF; ++f)
#pragma unroll
        for (int np = 0; np < kNP; ++np) {
          acc[f][2 * np].mma(a[f], b[np].x(), b[np].y(), item_ct1);
          acc[f][2 * np + 1].mma(a[f], b[np].z(), b[np].w(), item_ct1);
        }
    }
  }
}

template <int Cout, Acc A, bool CacheV = false, bool Rolling = false>
__dpct_inline__ void gate_tile(const Frag<A> (&acc)[kMF][Cout / 8], sycl::half* s, const Params& p, int ty0,
                               int tx0, int warp, int lane, bool& hit, const sycl::nd_item<3>& item_ct1) {
  // x de la tuile au pas Cout + 8, puis la 1×1 rangée (Cout² demi-flottants) juste après.
  const std::uint32_t w1s = smem_u32(s) + static_cast<std::uint32_t>(kTH * kTW * (Cout + 8) * 2);
  load_nhwc<Cout, 0, false, kTH, Rolling>(s, p.skip, Cout, p.fh, p.fw, ty0, tx0, item_ct1, p.skip_row_mask);
  for (int i = static_cast<int>(item_ct1.get_local_id(2)); i < Cout * Cout / 8; i += kThreads)
    cp_async16(w1s + static_cast<std::uint32_t>(i * 16), p.w1 + i, true);
  cp_async_wait_all();
  /*
  DPCT1065:50: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  gate<Cout, A, CacheV>(acc, s, w1s, p, warp, lane, hit, item_ct1);
}

// La fin d'une convolution, une fois les sommes dans acc et la mémoire partagée libre : épilogue (porte ou
// biais et Relu) vers s, puis l'écriture. Commune à conv_kernel et à wino_kernel (span_native_wino.cuh).
template <int Cout, Mode M, bool Relu, Acc A, bool CacheV = false, bool Rolling = false>
__dpct_inline__ void finish(const Frag<A> (&acc)[kMF][Cout / 8], sycl::half* s, const Params& p, int ty0,
                            int tx0, int warp, int lane, const sycl::nd_item<3>& item_ct1) {
  bool hit = false;  // une somme f16 débordée (sums)
  if constexpr (M == Mode::kGate) {
    gate_tile<Cout, A, CacheV, Rolling>(acc, s, p, ty0, tx0, warp, lane, hit, item_ct1);
  } else {
    plain<Cout, Relu, A>(acc, s, p.bias, warp, lane, hit);
  }
  // Rare : plusieurs fils écrivent la même valeur, sans atomique (note_overflow du FP8).
  if constexpr (A == Acc::kF16)
    if (hit && p.overflow != nullptr) *reinterpret_cast<volatile int*>(p.overflow) = 1;
  /*
  DPCT1065:51: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  if constexpr (M == Mode::kPixel)
    store_pixel(s, p, ty0, tx0, item_ct1);
  else
    store_nhwc<Cout, kTH, Rolling>(s, p, ty0, tx0, item_ct1);
}

// Une convolution entière. Sources : 1 (kImage, ou une NHWC), ou 4 (conv_cat, K = 4 · Cin). Shared : les
// poids partagés (accumulate_shared), leurs deux pas juste après la tuile.
template <int Cin, int Cout, int Taps, int Sources, Src From, Mode M, bool Relu, Acc A, bool Shared = false,
          bool CacheV = false, bool Rolling = false>
/*
DPCT1110:13: The total declared local variable size in device function conv_kernel exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void conv_kernel(Params p, const sycl::nd_item<3>& item_ct1, uint8_t* dpct_local) {
  static_assert(Cin % 16 == 0 && Cout % 16 == 0, "canaux par 16");
  static_assert(M != Mode::kGate || Cin == Cout, "la porte suit une conv carrée");
  constexpr int kHalo = Taps == 9 ? 1 : 0;
  auto smem_raw = (unsigned char*)dpct_local;
  auto* s = reinterpret_cast<sycl::half*>(smem_raw);
  const int warp = static_cast<int>(item_ct1.get_local_id(2)) >> 5,
            lane = static_cast<int>(item_ct1.get_local_id(2)) & 31;
  const int first = Rolling && p.mask != nullptr ? p.y0 & ~(kTH - 1) : p.y0;
  const int ty0 = first + static_cast<int>(item_ct1.get_group(1)) * kTH,
            tx0 = static_cast<int>(item_ct1.get_group(2)) * kTW;
  if (p.mask != nullptr) {  // tout le bloc sort ensemble, avant la première barrière
    const unsigned tile_row = Rolling ? static_cast<unsigned>(ty0 / kTH) : item_ct1.get_group(1);
    const unsigned tile = tile_row * item_ct1.get_group_range(2) + item_ct1.get_group(2);
    /*
    DPCT1098:52: The '*' expression is used instead of the __ldg call. These two expressions do not provide
    the exact same functionality. Check the generated code for potential precision and/or performance issues.
    */
    if (((*(p.mask + (tile >> 5U)) >> (tile & 31U)) & 1U) == 0U) return;
  }

  Frag<A> acc[kMF][Cout / 8];
#pragma unroll
  for (int f = 0; f < kMF; ++f)
#pragma unroll
    for (int nt = 0; nt < Cout / 8; ++nt) acc[f][nt].clear();

#pragma unroll 1
  for (int src = 0; src < Sources; ++src) {
    /*
    DPCT1118:12: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:55: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    if (src > 0) item_ct1.barrier();  // la source d'avant n'est plus lue
    if constexpr (From == Src::kImage) {
      load_image(s, p.in[0], p.fh, p.fw, ty0, tx0, item_ct1);
    } else {
      // Pas p.in[src] : un indice inconnu à la compilation copie le tableau des paramètres sur la pile.
      const sycl::half* from = src == 0 ? p.in[0] : src == 1 ? p.in[1] : src == 2 ? p.in[2] : p.in[3];
      int row_mask = -1;
      if constexpr (Rolling)
        row_mask = src == 0   ? p.input_row_mask[0]
                   : src == 1 ? p.input_row_mask[1]
                   : src == 2 ? p.input_row_mask[2]
                              : p.input_row_mask[3];
      load_nhwc<Cin, kHalo, Shared, kTH, Rolling>(s, from, p.in_ld != 0 ? p.in_ld : Cin, p.fh, p.fw, ty0, tx0,
                                                  item_ct1, row_mask);
      cp_async_wait_all();
    }
    /*
    DPCT1118:11: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:54: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();
    if constexpr (Shared) {
      constexpr int kTile = (kTH + 2 * kHalo) * (kTW + 2 * kHalo) * Tile<Cin, true>::kPitch * 16;
      accumulate_shared<Cin, Cout, Taps, A>(acc, s, p.w, smem_u32(s) + kTile, src * Taps * (Cin / 16), warp,
                                            lane, item_ct1);
    } else {
      accumulate<Cin, Cout, Taps, A>(acc, s, p.w, src * Taps * (Cin / 16), warp, lane, item_ct1);
    }
  }
  /*
  DPCT1065:53: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();  // la tuile d'entrée n'est plus lue : la mémoire partagée reçoit la sortie
  finish<Cout, M, Relu, A, CacheV, Rolling>(acc, s, p, ty0, tx0, warp, lane, item_ct1);
}

}  // namespace kirari::gpu::cuda::span_native
