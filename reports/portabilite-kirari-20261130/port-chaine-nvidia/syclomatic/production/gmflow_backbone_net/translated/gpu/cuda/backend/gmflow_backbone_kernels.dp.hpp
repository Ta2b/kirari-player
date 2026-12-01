#pragma once
// Noyaux du squelette CNN de GMFlow natif (docs/gmflow-natif.md), sur la famille de rife_native_kernels.cuh :
// mêmes tuiles (4 warps, Rows lignes par warp sur 32 colonnes), mêmes tranches de Kc canaux d'entrée, mêmes
// fragments et poids rangés, mêmes sommes du mma (accumulate) et même arrondi du biais (stage).
//
// La 7 × 7 de pas 2 charge les deux images de trois plans FP16. Le chemin normal applique Sub puis Div
// avec les arrondis FP16 du graphe et un halo nul. Avec les poids repliés, le halo vaut pad. Le morceau
// d'image est déplié en mémoire partagée en 160 valeurs par pixel de sortie, k = (dy · 7 + dx) · 3 + plan,
// zéros au-delà de 147 : une 1 × 1 de 160 canaux pour accumulate.
//
// Les 1 × 1 de pas 2 chargent un pixel sur deux dans la tuile d'une 1 × 1 de pas 1.
//
// InstanceNorm sans paramètres : l'épilogue ajoute Σx et Σx² de ce qu'il écrit (les valeurs FP16, après le
// biais) par image et par canal, en f32, avec une somme partielle par bloc. La convolution suivante
// normalise et applique la Relu à la tuile qu'elle charge (kNorm), en f32 puis arrondi FP16, comme le PReLU à
// la lecture de RIFE ; le bord hors de l'image reste nul.
//
// La fin de bloc résiduel se fait élément par élément : relu(raccourci + bloc), chacun normalisé s'il le
// faut, une seule écriture FP16.
//
// Les tenseurs d'une image à la suite de l'autre. En reprise, la grille ne couvre que l'image droite.
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <cstdint>

#include "gpu/cuda/backend/rife_native_kernels.dp.hpp"

namespace kirari::gpu::cuda::gmflow_backbone {

namespace rn = rife_native;
using rn::Acc;
using rn::kThreads;
using rn::kTW;
using rn::kWarps;

// La lecture d'une convolution : NHWC tel quel (par cp.async), ou NHWC normalisé puis Relu (kNorm).
enum class In : int { kPlain, kNorm };

inline constexpr int kMaxChannels = 128;
inline constexpr int kStemK = 160;         // 7 · 7 · 3 = 147 produits, par 16
inline constexpr int kStemRows = 1;        // tuile de 4 × 32 pixels de sortie
inline constexpr int kStemPatchRows = 13;  // (4 - 1) · 2 + 7 lignes d'image
inline constexpr int kStemPatchCols = 69;  // (32 - 1) · 2 + 7 colonnes
inline constexpr int kStemLds = kStemK + 8;
inline constexpr int kReduceBytes = kThreads * 4 * 4;  // Σ et Σ² de deux canaux par fil

struct Params {
  const sycl::half* in = nullptr;  // NHWC à in_ld canaux ; la 7 × 7 : les trois plans de chaque image
  int in_ld = 0;
  int ih = 0, iw = 0;
  const sycl::float2* in_stats = nullptr;  // kNorm : [image][in_ld] de (moyenne, inverse de l'écart-type)
  sycl::half* out = nullptr;               // NHWC à out_ld canaux
  int out_ld = 0;
  int oh = 0, ow = 0;
  float* partial_stats = nullptr;  // non nul : [image][tuile spatiale][Σx, Σx²][out_ld]
  const sycl::uint4* w = nullptr;  // poids rangés, un paquet par tuile de sortie
  const float* bias = nullptr;
  int cin = 0;          // multiple de Kc (la 7 × 7 : kStemK)
  int tiles = 1;        // tuiles de CT canaux de sortie
  int first_image = 0;  // 1 : seul le côté droit est calculé
  bool swap_output_images = false;
  float pad[3] = {0.F, 0.F,
                  0.F};  // la 7 × 7 : moyennes, également utilisées comme halo avec les poids repliés
  float deviation[3] = {0.F, 0.F, 0.F};
  bool normalize_image = false;
};

// Huit valeurs FP16 normalisées puis Relu, arrondies en FP16.
__dpct_inline__ sycl::uint4 normalize8(sycl::uint4 v, const float (&m)[8], const float (&r)[8]) {
  std::uint32_t w[4] = {v.x(), v.y(), v.z(), v.w()};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    sycl::half2 h;
    *reinterpret_cast<std::uint32_t*>(&h) = w[j];
    const sycl::float2 f = h.template convert<float, sycl::rounding_mode::automatic>();
    h = sycl::float2(sycl::fmax((f.x() - m[2 * j]) * r[2 * j], 0.F),
                     sycl::fmax((f.y() - m[2 * j + 1]) * r[2 * j + 1], 0.F))
            .convert<sycl::half, sycl::rounding_mode::rte>();
    w[j] = *reinterpret_cast<std::uint32_t*>(&h);
  }
  return sycl::uint4(w[0], w[1], w[2], w[3]);
}

// La tranche [c0, c0 + Kc) de la tuile d'entrée en mémoire partagée (pas Kc + 8), IR × IC pixels lus de Step
// en Step depuis (y0, x0), rangés comme rn::load_nhwc (colonnes paires puis impaires en pas 2, GS = 2) ;
// zéros hors de l'image. kNorm : normalisés et Relu, stats les sommes de l'image.
template <int Kc, int GS, int Step, int IR, int IC, In I>
/*
DPCT1110:7: The total declared local variable size in device function load_tile exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void load_tile(sycl::half* s, const Params& p, const sycl::half* in,
                               const sycl::float2* stats, int c0, int y0, int x0) {
  auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  constexpr int kChunks = Kc / 8, kLds = Kc + 8;
  static_assert(kThreads % kChunks == 0, "chaque fil garde ses huit canaux");
  const int chunk = static_cast<int>(item_ct1.get_local_id(2)) % kChunks;
  float m[8] = {}, r[8] = {};
  if constexpr (I == In::kNorm) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      /*
      DPCT1098:23: The '*' expression is used instead of the __ldg call. These two expressions do not provide
      the exact same functionality. Check the generated code for potential precision and/or performance
      issues.
      */
      const sycl::float2 n = *(stats + c0 + chunk * 8 + j);
      m[j] = n.x();
      r[j] = n.y();
    }
  }
  const std::uint32_t base = rn::smem_u32(s);
  for (int i = static_cast<int>(item_ct1.get_local_id(2)); i < IR * IC * kChunks; i += kThreads) {
    const int q = i / kChunks;
    const int row = q / IC, col = q - row * IC;
    const int y = y0 + row * Step, x = x0 + col * Step;
    const bool ok = y >= 0 && y < p.ih && x >= 0 && x < p.iw;
    const sycl::half* from = ok ? in + (static_cast<long>(y) * p.iw + x) * p.in_ld + c0 + chunk * 8 : in;
    const int at = (row * IC + rn::smem_col<GS, IC>(col)) * kLds + chunk * 8;
    if constexpr (I == In::kNorm) {
      *reinterpret_cast<sycl::uint4*>(s + at) =
          /*
          DPCT1098:24: The '*' expression is used instead of the __ldg call. These two expressions do not
          provide the exact same functionality. Check the generated code for potential precision and/or
          performance issues.
          */
          ok ? normalize8(*from, m, r) : sycl::uint4(0U, 0U, 0U, 0U);
    } else {
      rn::cp_async16(base + static_cast<std::uint32_t>(at * 2), from, ok);
    }
  }
}

// La tuile de sortie (mémoire partagée, pas CT + 8) vers out, en lignes entières.
template <int CT, int Rows, bool Relu>
__dpct_inline__ void store_tile(const sycl::half* o, const Params& p, sycl::half* out, int ty0, int tx0,
                                int n0) {
  constexpr int kTH = kWarps * Rows, kLdo = CT + 8, kChunks = CT / 8;
  for (int i = static_cast<int>(sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_id(2));
       i < kTH * kTW * kChunks; i += kThreads) {
    const int q = i / kChunks, c = i - q * kChunks;
    const int y = ty0 + q / kTW, x = tx0 + q % kTW;
    if (y >= p.oh || x >= p.ow) continue;
    sycl::uint4 values = *reinterpret_cast<const sycl::uint4*>(o + q * kLdo + c * 8);
    if constexpr (Relu) {
      auto* halves = reinterpret_cast<sycl::half2*>(&values);
      const sycl::half2 zero = sycl::float2(0.F, 0.F).convert<sycl::half, sycl::rounding_mode::rte>();
#pragma unroll
      for (int j = 0; j < 4; ++j) halves[j] = dpct::fmax_nan(halves[j], zero);
    }
    *reinterpret_cast<sycl::uint4*>(out + (static_cast<long>(y) * p.ow + x) * p.out_ld + n0 + c * 8) = values;
  }
}

// Σx et Σx² des canaux [n0, n0 + CT) des pixels valides de cette tuile. Chaque fil somme deux canaux
// pour un groupe de pixels. Le résultat du CTA est relu dans un ordre fixe par la réduction suivante.
template <int CT, int Rows>
__dpct_inline__ void store_stats(const sycl::half* o, sycl::float4* red, const Params& p, float* sum, int ty0,
                                 int tx0, int n0) {
  auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  constexpr int kTH = kWarps * Rows, kLdo = CT + 8, kPairs = CT / 2, kGroups = kThreads / kPairs;
  const int pair = static_cast<int>(item_ct1.get_local_id(2)) % kPairs,
            group = static_cast<int>(item_ct1.get_local_id(2)) / kPairs;
  sycl::float4 acc = sycl::float4(0.F, 0.F, 0.F, 0.F);
  for (int q = group; q < kTH * kTW; q += kGroups) {
    if (ty0 + q / kTW >= p.oh || tx0 + q % kTW >= p.ow) continue;
    const sycl::float2 v = (*reinterpret_cast<const sycl::half2*>(o + q * kLdo + 2 * pair))
                               .template convert<float, sycl::rounding_mode::automatic>();
    acc.x() += v.x();
    acc.y() += v.y();
    acc.z() += v.x() * v.x();
    acc.w() += v.y() * v.y();
  }
  red[item_ct1.get_local_id(2)] = acc;
  /*
  DPCT1065:25: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  if (static_cast<int>(item_ct1.get_local_id(2)) < CT) {
    const int n = static_cast<int>(item_ct1.get_local_id(2)), odd = n & 1;
    float s = 0.F, s2 = 0.F;
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      const sycl::float4 v = red[g * kPairs + (n >> 1)];
      s += odd != 0 ? v.y() : v.x();
      s2 += odd != 0 ? v.w() : v.z();
    }
    sum[n0 + n] = s;
    sum[p.out_ld + n0 + n] = s2;
  }
}

// La fin d'une convolution : biais et arrondi FP16 en mémoire partagée (s), écriture, puis les statistiques.
template <int CT, int Rows, Acc A, bool Relu = false>
__dpct_inline__ void finish(const rn::Frag<A> (&acc)[Rows * 2][CT / 8], sycl::half* s, const Params& p,
                            int image, int tile, int ty0, int tx0, int warp, int lane) {
  auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  constexpr int kTH = kWarps * Rows;
  const int n0 = tile * CT;
  rn::stage<CT, Rows, A>(acc, s, p.bias + n0, warp, lane);
  /*
  DPCT1065:26: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  const int out_image = image ^ static_cast<int>(p.swap_output_images);
  store_tile<CT, Rows, Relu>(s, p, p.out + static_cast<long>(out_image) * p.oh * p.ow * p.out_ld, ty0, tx0,
                             n0);
  if constexpr (!Relu) {
    if (p.partial_stats != nullptr) {
      auto* red = reinterpret_cast<sycl::float4*>(s + kTH * kTW * (CT + 8));
      const long cell = (static_cast<long>(image) * item_ct1.get_group_range(1) + item_ct1.get_group(1)) *
                            item_ct1.get_group_range(2) +
                        item_ct1.get_group(2);
      store_stats<CT, Rows>(s, red, p, p.partial_stats + 2L * cell * p.out_ld, ty0, tx0, n0);
    }
  }
}

// Une convolution KH × KH (3 ou 1) de pas S, bord KH / 2. Une 1 × 1 de pas 2 lit un pixel sur deux dans une
// tuile de pas 1.
template <int Kc, int CT, int KH, int S, int Rows, In I, Acc A, bool Relu = false>
/*
DPCT1110:10: The total declared local variable size in device function conv_kernel exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void conv_kernel(Params p, uint8_t* dpct_local) {
  auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  static_assert(Kc % 16 == 0 && CT % 16 == 0 && CT <= 64, "canaux par 16");
  static_assert(I == In::kPlain || (KH == 3 && S == 1), "normalisation à la lecture : 3 × 3 de pas 1");
  constexpr int kGS = KH == 1 ? 1 : S;
  constexpr int kStep = KH == 1 ? S : 1;
  constexpr int kTaps = KH * KH;
  using G = rn::Geometry<KH, kGS, Rows>;
  auto smem_raw = (unsigned char*)dpct_local;
  auto* s = reinterpret_cast<sycl::half*>(smem_raw);
  const int warp = static_cast<int>(item_ct1.get_local_id(2)) >> 5,
            lane = static_cast<int>(item_ct1.get_local_id(2)) & 31;
  const int ty0 = static_cast<int>(item_ct1.get_group(1)) * G::kTH,
            tx0 = static_cast<int>(item_ct1.get_group(2)) * kTW;
  const int batch = static_cast<int>(item_ct1.get_group(0)) / p.tiles;
  const int image = p.first_image + batch, tile = static_cast<int>(item_ct1.get_group(0)) - batch * p.tiles;
  const sycl::half* in = p.in + static_cast<long>(image) * p.ih * p.iw * p.in_ld;
  const sycl::float2* stats = I == In::kNorm ? p.in_stats + static_cast<long>(image) * p.in_ld : nullptr;
  const int kcs = p.cin / 16;
  const sycl::uint4* w = p.w + static_cast<long>(tile) * kTaps * kcs * (CT / 16) * 32;
  const int y0 = ty0 * S - KH / 2, x0 = tx0 * S - KH / 2;

  rn::Frag<A> acc[Rows * 2][CT / 8];
#pragma unroll
  for (int f = 0; f < Rows * 2; ++f)
#pragma unroll
    for (int nt = 0; nt < CT / 8; ++nt) acc[f][nt].clear();
#pragma unroll 1
  for (int q = 0; q < p.cin / Kc; ++q) {
    /*
    DPCT1118:9: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:29: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    if (q > 0) item_ct1.barrier();  // la tranche d'avant n'est plus lue
    load_tile<Kc, kGS, kStep, G::kIR, G::kIC, I>(s, p, in, stats, q * Kc, y0, x0);
    if constexpr (I == In::kPlain) rn::cp_async_wait_all();
    /*
    DPCT1118:8: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:28: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();
    rn::accumulate<Kc, CT, KH, kGS, Rows, A>(acc, s, w, q, kcs, 0, kTaps, warp, lane);
  }
  /*
  DPCT1065:27: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();  // la tuile d'entrée n'est plus lue : la mémoire partagée reçoit la sortie
  finish<CT, Rows, A, Relu>(acc, s, p, image, tile, ty0, tx0, warp, lane);
}

// La 7 × 7 de pas 2 sur les trois plans de l'image : le morceau d'image (13 × 69 pixels pour une tuile de
// 4 × 32, pad hors de l'image), puis déplié, le fil q remplissant la ligne de son pixel de sortie.
template <int CT, Acc A>
/*
DPCT1110:11: The total declared local variable size in device function stem_kernel exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void stem_kernel(Params p, uint8_t* dpct_local) {
  auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  using G = rn::Geometry<1, 1, kStemRows>;
  static_assert(G::kTH * kTW == kThreads, "un fil par pixel de sortie");
  constexpr int kPatch = kStemPatchRows * kStemPatchCols;
  auto smem_raw = (unsigned char*)dpct_local;
  auto* s = reinterpret_cast<sycl::half*>(smem_raw);
  sycl::half* patch = s + kThreads * kStemLds;
  const int warp = static_cast<int>(item_ct1.get_local_id(2)) >> 5,
            lane = static_cast<int>(item_ct1.get_local_id(2)) & 31;
  const int ty0 = static_cast<int>(item_ct1.get_group(1)) * G::kTH,
            tx0 = static_cast<int>(item_ct1.get_group(2)) * kTW;
  const int batch = static_cast<int>(item_ct1.get_group(0)) / p.tiles;
  const int image = p.first_image + batch, tile = static_cast<int>(item_ct1.get_group(0)) - batch * p.tiles;
  const long plane = static_cast<long>(p.ih) * p.iw;
  const sycl::half* in = p.in + 3L * image * plane;
  const int y0 = ty0 * 2 - 3, x0 = tx0 * 2 - 3;
  for (int i = static_cast<int>(item_ct1.get_local_id(2)); i < kPatch; i += kThreads) {
    const int y = y0 + i / kStemPatchCols, x = x0 + i % kStemPatchCols;
    const bool ok = y >= 0 && y < p.ih && x >= 0 && x < p.iw;
    const long at = ok ? static_cast<long>(y) * p.iw + x : 0;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const sycl::half mean =
          sycl::vec<float, 1>(p.pad[c]).convert<sycl::half, sycl::rounding_mode::rte>()[0];
      sycl::half value = ok ? in[c * plane + at] : mean;
      if (p.normalize_image) {
        const sycl::half centered = value - mean;
        /*
        DPCT1013:30: The rounding mode could not be specified and the generated code may have different
        accuracy than the original code. Verify the correctness. SYCL math built-in function rounding mode is
        aligned with OpenCL C 1.2 standard.
        */
        value = sycl::vec<float, 1>(
                    sycl::vec<sycl::half, 1>(centered).convert<float, sycl::rounding_mode::automatic>()[0] /
                    p.deviation[c])
                    .convert<sycl::half, sycl::rounding_mode::rte>()[0];
      }
      patch[c * kPatch + i] = value;
    }
  }
  /*
  DPCT1065:31: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  {
    const int py = static_cast<int>(item_ct1.get_local_id(2)) / kTW,
              px = static_cast<int>(item_ct1.get_local_id(2)) % kTW;
    const sycl::half* from = patch + 2 * py * kStemPatchCols + 2 * px;
    sycl::half* row = s + item_ct1.get_local_id(2) * kStemLds;
    // La valeur k du pixel : prise k / 3 (ligne, colonne), plan k % 3 ; zéro au-delà des 147.
    const auto at = [&](int k) -> std::uint32_t {
      if (k >= 7 * 7 * 3) return 0U;
      const int tap = k / 3;
      return sycl::bit_cast<unsigned short, sycl::half>(
          from[(k % 3) * kPatch + (tap / 7) * kStemPatchCols + tap % 7]);
    };
#pragma unroll
    for (int k0 = 0; k0 < kStemK; k0 += 8) {
      std::uint32_t w[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) w[j] = at(k0 + 2 * j) | (at(k0 + 2 * j + 1) << 16U);
      *reinterpret_cast<sycl::uint4*>(row + k0) = sycl::uint4(w[0], w[1], w[2], w[3]);
    }
  }
  /*
  DPCT1065:32: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  rn::Frag<A> acc[kStemRows * 2][CT / 8];
#pragma unroll
  for (int f = 0; f < kStemRows * 2; ++f)
#pragma unroll
    for (int nt = 0; nt < CT / 8; ++nt) acc[f][nt].clear();
  const sycl::uint4* w = p.w + static_cast<long>(tile) * (kStemK / 16) * (CT / 16) * 32;
  rn::accumulate<kStemK, CT, 1, 1, kStemRows, A>(acc, s, w, 0, kStemK / 16, 0, 1, warp, lane);
  /*
  DPCT1065:33: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  finish<CT, kStemRows, A>(acc, s, p, image, tile, ty0, tx0, warp, lane);
}

}  // namespace kirari::gpu::cuda::gmflow_backbone
