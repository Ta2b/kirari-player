// Règles communes des noyaux pixel du backend TensorRT (étude 3) : blocs de 256 fils (16 × 16, mesure
// comprise), au moins quatre blocs résidents par SM, soit 64 registres au plus par fil ;
// trois pour les noyaux lourds (warp, Area : 85 registres, la moitié des fils d'un SM d'Ada). ptxas
// refuse tout débordement de registres (--warn-on-spills en erreur, CMakeLists.txt).
// Réductions d'un bloc par mélange de registres, sans arbre en mémoire partagée.
#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <cstdint>

#include "gpu/cuda/backend/ring_surface.h"

namespace kirari::gpu::cuda {

inline constexpr int kPixelThreads = 256;
inline constexpr int kPixelBlocksPerSm = 4;
inline constexpr int kHeavyBlocksPerSm = 3;
inline constexpr int kWarpSize = 32;

// Combine value sur tout le bloc (op associative, identity neutre) ; le résultat vaut dans le fil 0.
// Chaque fil du bloc doit l'appeler, y compris hors de l'image (avec identity).
// Réentrante : la barrière finale garde warps tant que les fils de tête le lisent, deux appels de
// suite dans un même noyau (somme puis maximum) ne se marchent pas dessus (A01-07).
template <typename Op>
float block_reduce(float value, float identity, Op op, float *warps) {
  auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();

  const int t =
      static_cast<int>(item_ct1.get_local_id(1) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2));
  for (int offset = kWarpSize / 2; offset > 0; offset /= 2)
    /*
    DPCT1121:1: Make sure that the "value" which is used in the SYCL group function/algorithm is initialized.
    */
    value = op(value,
               dpct::shift_sub_group_left(sycl::ext::oneapi::this_work_item::get_sub_group(), value, offset));
  if (t % kWarpSize == 0) warps[t / kWarpSize] = value;
  /*
  DPCT1065:36: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  const int count = static_cast<int>(item_ct1.get_local_range(2) * item_ct1.get_local_range(1)) / kWarpSize;
  value = t < count ? warps[t] : identity;
  if (t < kWarpSize) {
    for (int offset = kWarpSize / 2; offset > 0; offset /= 2)
      /*
      DPCT1121:2: Make sure that the "value" which is used in the SYCL group function/algorithm is
      initialized.
      */
      value = op(value, dpct::shift_sub_group_left(sycl::ext::oneapi::this_work_item::get_sub_group(), value,
                                                   offset));
  }
  /*
  DPCT1065:37: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  return value;
}

// kernels/spec/color.h unorm16 : clamp, × 65535, + 0,5, troncature.
inline unsigned short unorm16(float v) {
  v = v != v ? 0.0F : sycl::fmin(sycl::fmax(v, 0.0F), 1.0F);  // NaN donne 0
  return static_cast<unsigned short>(v * 65535.0F + 0.5F);
}

// kernels/spec/ring_pack.h, aux mêmes arrondis (sans contraction en FMA) : unorm10, ring_hash, ring_tpdf,
// unorm10_dithered.
inline float clamp_unit(float v) {
  return v != v ? 0.0F : sycl::fmin(sycl::fmax(v, 0.0F), 1.0F);  // NaN donne 0
}
inline std::uint32_t unorm10(float v) {
  /*
  DPCT1013:38: The rounding mode could not be specified and the generated code may have different accuracy
  than the original code. Verify the correctness. SYCL math built-in function rounding mode is aligned with
  OpenCL C 1.2 standard.
  */
  return static_cast<std::uint32_t>(clamp_unit(v) * 1023.0F + 0.5F);
}
inline std::uint32_t ring_hash(std::uint32_t x, std::uint32_t y, std::uint32_t salt) {
  std::uint32_t v = x * 0x9E3779B1U ^ y * 0x85EBCA77U ^ salt * 0xC2B2AE3DU;
  v = v * 747796405U + 2891336453U;
  v = ((v >> ((v >> 28U) + 4U)) ^ v) * 277803737U;
  return (v >> 22U) ^ v;
}
inline float ring_uniform(std::uint32_t x, std::uint32_t y, std::uint32_t salt) {
  /*
  DPCT1013:39: The rounding mode could not be specified and the generated code may have different accuracy
  than the original code. Verify the correctness. SYCL math built-in function rounding mode is aligned with
  OpenCL C 1.2 standard.
  */
  return static_cast<float>(ring_hash(x, y, salt) >> 8U) * 1.0F / 16777216.0F;
}
inline std::uint32_t unorm10_dithered(float v, int x, int y) {
  const auto ux = static_cast<std::uint32_t>(x);
  const auto uy = static_cast<std::uint32_t>(y);
  /*
  DPCT1013:40: The rounding mode could not be specified and the generated code may have different accuracy
  than the original code. Verify the correctness. SYCL math built-in function rounding mode is aligned with
  OpenCL C 1.2 standard.
  */
  const float noise = ring_uniform(ux, uy, 5U) + ring_uniform(ux, uy, 6U) + -1.0F;
  /*
  DPCT1013:41: The rounding mode could not be specified and the generated code may have different accuracy
  than the original code. Verify the correctness. SYCL math built-in function rounding mode is aligned with
  OpenCL C 1.2 standard.
  */
  const float biased = clamp_unit(v) * 1023.0F + 0.5F + noise;
  if (!(biased > 0.0F)) return 0U;
  return biased >= 1023.0F ? 1023U : static_cast<std::uint32_t>(biased);
}

// Un pixel RGB dans un emplacement de l'anneau, alpha opaque (étape 5.5b, seule fonction d'écriture de
// l'anneau). RGBA16 : unorm16 de chaque canal ; RGB10A2 : r | g << 10 | b << 20 | 3 << 30
// (kernels/spec/ring_pack.h), tramé si surface.dither.
inline void store_ring(const RingSurface& surface, int x, int y, float fr, float fg, float fb) {
  if (surface.packing == RingPacking::Rgb10a2) {
    const std::uint32_t pr = surface.dither ? unorm10_dithered(fr, x, y) : unorm10(fr);
    const std::uint32_t pg = surface.dither ? unorm10_dithered(fg, x, y) : unorm10(fg);
    const std::uint32_t pb = surface.dither ? unorm10_dithered(fb, x, y) : unorm10(fb);
    const std::uint32_t pixel = pr | (pg << 10U) | (pb << 20U) | (3U << 30U);
    /*
    DPCT1119:4: Migration of surf2Dwrite is not supported, please try to remigrate with option:
    --use-experimental-features=bindless_images.
    */
    surf2Dwrite(pixel, surface.object, x * static_cast<int>(sizeof(std::uint32_t)), y);
    return;
  }
  const sycl::ushort4 pixel = sycl::ushort4(unorm16(fr), unorm16(fg), unorm16(fb), 65535);
  /*
  DPCT1119:3: Migration of surf2Dwrite is not supported, please try to remigrate with option:
  --use-experimental-features=bindless_images.
  */
  surf2Dwrite(pixel, surface.object, x * static_cast<int>(sizeof(sycl::ushort4)), y);
}

// Le même depuis le FP16 d'un tenseur : RGBA16 au bit près de ce que write_rgba16 écrivait (ref::to_rgba16).
inline void store_ring(const RingSurface& surface, int x, int y, sycl::half r, sycl::half g, sycl::half b) {
  store_ring(surface, x, y, sycl::vec<sycl::half, 1>(r).convert<float, sycl::rounding_mode::automatic>()[0],
             sycl::vec<sycl::half, 1>(g).convert<float, sycl::rounding_mode::automatic>()[0],
             sycl::vec<sycl::half, 1>(b).convert<float, sycl::rounding_mode::automatic>()[0]);
}

struct Sum {
  float operator()(float a, float b) const { return a + b; }
};
struct Max {
  float operator()(float a, float b) const { return sycl::fmax(a, b); }
};

}  // namespace kirari::gpu::cuda
