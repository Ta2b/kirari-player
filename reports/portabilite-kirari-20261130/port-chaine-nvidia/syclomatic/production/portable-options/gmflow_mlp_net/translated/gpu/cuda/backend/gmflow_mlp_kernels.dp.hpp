#pragma once
// Le MLP fondu des couches de cross-attention du transformeur de GMFlow natif (docs/gmflow-natif.md, « MLP
// natif (PR 3) ») : out = x + LayerNorm(W2 · GELU(W1 · [x, message])), par jeton, 128 canaux, couche cachée
// de hidden canaux (1024), sans biais aux deux GEMM, GELU exacte (erf), LayerNorm à échelle et décalage
// appris : ce que fait le graphe exporté, que prepare/gmflow_mlp.h vérifie nœud par nœud.
//
// Un bloc de W warps prend 16 · W jetons : [x, message] (256 canaux FP16) en mémoire partagée, chargés une
// fois. Chaque warp tient 16 jetons. Pour chaque tranche de 64 canaux de la couche cachée : H = X · W1
// (mma.sync m16n8k16, sommes A), GELU en f32 arrondie en FP16 directement dans les fragments A du mma suivant
// (la sortie m16n8 de deux tuiles voisines est le fragment A m16k16 : ni mémoire partagée ni mémoire
// globale), puis O += H · W2. O (16 jetons × 128 canaux en f32 par warp) reste en registres jusqu'à la fin :
// LayerNorm de chaque ligne (les quatre fils d'une ligne réduits par __shfl_xor), résiduel lu dans la tuile x
// en mémoire partagée, arrondi FP16, écriture en lignes entières. La couche cachée n'est jamais écrite.
//
// Les poids passent par un anneau de trois étages de 4 Ko en mémoire partagée (cp.async), communs aux warps
// du bloc : la L2 ne les donne qu'une fois par bloc. gmflow_mlp_net.cu les range en un flux d'étages dans
// l'ordre où le noyau les prend : pour chaque tranche, 8 étages de W1 (deux pas k de 16 entrées × 4 paires de
// tuiles n8 × 32 lanes) puis 4 étages de W2 (un pas k × 8 paires × 32 lanes) ; un uint4 par lane et par
// paire, b0 et b1 des deux tuiles, l'ordre des fragments B de rife_native::accumulate.
//
// Petites grilles (le huitième au demi-flot : 30 blocs) : la couche cachée se découpe entre splits blocs
// (blockIdx.y), chacun écrit sa part de O en f32 dans partial, et finish_kernel somme les parts dans un ordre
// fixe (déterministe), puis fait LayerNorm et résiduel.
//
// Sommes (Acc de rife_native_kernels.cuh) : gmflow_mlp_net.cu n'instancie que kF32 ; kMixed reporterait en
// f32 tous les quatre pas k de la première GEMM et à la fin de chaque tranche de la seconde (promote).
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <cstdint>

#include "gpu/cuda/backend/rife_native_kernels.dp.hpp"

namespace kirari::gpu::cuda::gmflow_mlp {

namespace rn = rife_native;
using rn::Acc;

inline constexpr int kChannels = 128;      // C
inline constexpr int kIn = 2 * kChannels;  // [x, message]
inline constexpr int kHiddenTile = 64;     // canaux cachés par tranche
inline constexpr int kRows = 16;           // jetons par warp
inline constexpr int kLdx = kIn + 8;       // pas d'une ligne de la tuile (ldmatrix sans conflit de banques)
inline constexpr int kK1 = kIn / 16;       // pas k de la première GEMM
inline constexpr int kNP1 = kHiddenTile / 16;  // paires de tuiles n8 de H
inline constexpr int kK2 = kHiddenTile / 16;   // pas k de la seconde GEMM par tranche
inline constexpr int kNP2 = kChannels / 16;    // paires de tuiles n8 de O
inline constexpr int kTiles = kChannels / 8;   // tuiles n8 de O
inline constexpr int kStageVec = 256;          // uint4 par étage (4 Ko)
inline constexpr int kStages = 3;              // étages de l'anneau
inline constexpr int kW1Stages = kK1 / 2;      // deux pas k de W1 par étage
inline constexpr int kChunkStages = kW1Stages + kK2;
inline constexpr float kInvSqrt2 = 0.70710678118654752F;
static_assert(2 * kNP1 * 32 == kStageVec && kNP2 * 32 == kStageVec, "un étage : 2 pas de W1 ou 1 pas de W2");

// La forme d'un bloc de Warps warps.
template <int Warps>
struct Block {
  static constexpr int kThreads = Warps * 32;
  static constexpr int kTokens = Warps * kRows;
  static constexpr int kTileBytes = kTokens * kLdx * 2;
  static constexpr int kSmemBytes = kTileBytes + kStages * kStageVec * 16;
  static constexpr int kWideSmemBytes = kTileBytes + 4 * kStageVec * 16;
};

struct Params {
  const sycl::half* x = nullptr;        // [tokens][128] FP16 : la source (le résiduel)
  const sycl::half* message = nullptr;  // [tokens][128] FP16 : la sortie de l'attention, après sa LayerNorm
  sycl::half* out = nullptr;  // [tokens][128] FP16 ; peut être x (chaque bloc lit sa tuile avant d'écrire)
  long tokens = 0;
  int hidden = 0;                // multiple de kHiddenTile
  int splits = 1;                // parts de la couche cachée (blockIdx.y)
  float* partial = nullptr;      // splits > 1 : [splits][tokens][128] f32
  const sycl::uint4* w = nullptr;  // le flux d'étages de la couche (gmflow_mlp_net.cu)
  const float* gamma = nullptr;  // LayerNorm, 128 valeurs chacun
  const float* beta = nullptr;
  float eps = 1e-5F;
};

__dpct_inline__ void cp_async_commit() {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 800
  /*
  DPCT1026:6: The call to "cp.async.commit_group;
" was removed because current "cp.async" is migrated to synchronous copy operation. You may need to adjust the
code to tune the performance.
  */

#endif
}
// Attendre que N groupes au plus restent en vol (sm_75 : les copies sont déjà faites).
template <int N>
__dpct_inline__ void cp_async_wait() {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 800
  /*
  DPCT1026:7: The call to "cp.async.wait_group %0;
" was removed because current "cp.async" is migrated to synchronous copy operation. You may need to adjust the
code to tune the performance.
  */

#endif
}

// La tuile [x, message] des jetons [t0, t0 + Tokens) : ligne r, canaux 0-127 = x, 128-255 = message ; zéros
// au-delà de tokens.
template <int Threads, int Tokens>
__dpct_inline__ void load_tokens(sycl::half* s, const Params& p, long t0, const sycl::nd_item<3>& item_ct1) {
  constexpr int kChunks = kIn / 8;  // paquets de 16 octets par ligne
  const std::uint32_t base = rn::smem_u32(s);
  for (int i = static_cast<int>(item_ct1.get_local_id(2)); i < Tokens * kChunks; i += Threads) {
    const int r = i / kChunks, c = i - r * kChunks;
    const long token = t0 + r;
    const bool ok = token < p.tokens;
    const sycl::half* from = c < kChunks / 2 ? p.x + token * kChannels + c * 8
                                             : p.message + token * kChannels + (c - kChunks / 2) * 8;
    rn::cp_async16(base + static_cast<std::uint32_t>((r * kLdx + c * 8) * 2), ok ? from : p.x, ok);
  }
}

// L'anneau des poids : les étages [next, end) du flux restent à lancer.
struct Ring {
  const sycl::uint4* w;
  sycl::uint4* slots;
  int next;
  int end;
};

// Lance l'étage next dans sa place (un groupe cp.async, vide au-delà de la fin : le compte reste régulier).
template <int Threads>
__dpct_inline__ void issue(Ring& r, const sycl::nd_item<3>& item_ct1) {
  if (r.next < r.end) {
    const sycl::uint4* from = r.w + static_cast<long>(r.next) * kStageVec;
    const std::uint32_t to = rn::smem_u32(r.slots + (r.next % kStages) * kStageVec);
    for (int i = static_cast<int>(item_ct1.get_local_id(2)); i < kStageVec; i += Threads)
      rn::cp_async16(to + static_cast<std::uint32_t>(i * 16), from + i, true);
  }
  cp_async_commit();
  ++r.next;
}

// L'étage q, prêt pour tous les fils ; l'étage q + 2 part dans la place de q - 1, que tous ont finie.
template <int Threads>
__dpct_inline__ const sycl::uint4* acquire(Ring& r, int q, const sycl::nd_item<3>& item_ct1) {
  cp_async_wait<kStages - 2>();
  /*
  DPCT1065:24: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  issue<Threads>(r, item_ct1);
  return r.slots + (q % kStages) * kStageVec;
}

// L'anneau large utilise deux cases de deux étages. L'ancienne case n'est réutilisée
// qu'après le point de rendez-vous qui publie la suivante ; une copie reste en vol pendant le calcul.
template <int Threads>
__dpct_inline__ void issue_wide(Ring& r, const sycl::nd_item<3>& item_ct1) {
  if (r.next == r.end) return;
  constexpr int kVectors = 2 * kStageVec;
  const sycl::uint4* from = r.w + static_cast<long>(r.next) * kVectors;
  const std::uint32_t to = rn::smem_u32(r.slots + (r.next & 1) * kVectors);
  for (int i = static_cast<int>(item_ct1.get_local_id(2)); i < kVectors; i += Threads)
    rn::cp_async16(to + static_cast<std::uint32_t>(i * 16), from + i, true);
  cp_async_commit();
  ++r.next;
}

template <int Threads>
__dpct_inline__ const sycl::uint4* acquire_wide(Ring& r, int q, const sycl::nd_item<3>& item_ct1) {
  cp_async_wait<0>();
  /*
  DPCT1065:25: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  issue_wide<Threads>(r, item_ct1);
  return r.slots + (q & 1) * (2 * kStageVec);
}

// Un étage de W1 : les pas k 2i et 2i + 1 de H = X · W1. a_base : l'adresse ldmatrix de la lane (ligne lane %
// 16 du warp, demi-K lane / 16) ; slot : l'étage en mémoire partagée.
template <Acc A>
__dpct_inline__ void gemm1_stage(rn::Frag<A> (&h)[2 * kNP1], std::uint32_t a_base, const sycl::uint4* slot,
                                 int i, int lane, const sycl::nd_item<3>& item_ct1) {
#pragma unroll
  for (int kl = 0; kl < 2; ++kl) {
    std::uint32_t a[4];
    rn::ldmatrix4(a, a_base + static_cast<std::uint32_t>((2 * i + kl) * 16 * 2), item_ct1);
#pragma unroll
    for (int np = 0; np < kNP1; ++np) {
      const sycl::uint4 b = slot[(kl * kNP1 + np) * 32 + lane];
      h[2 * np].mma(a, b.x(), b.y(), item_ct1);
      h[2 * np + 1].mma(a, b.z(), b.w(), item_ct1);
    }
  }
}

using InputStage = std::uint32_t[2][4];

__dpct_inline__ void load_input_stage(InputStage& a, std::uint32_t a_base, int i,
                                      const sycl::nd_item<3>& item_ct1) {
#pragma unroll
  for (int kl = 0; kl < 2; ++kl)
    rn::ldmatrix4(a[kl], a_base + static_cast<std::uint32_t>((2 * i + kl) * 16 * 2), item_ct1);
}

template <Acc A>
__dpct_inline__ void gemm1_stage(rn::Frag<A> (&h)[2 * kNP1], const InputStage& a, const sycl::uint4* slot,
                                 int lane, const sycl::nd_item<3>& item_ct1) {
#pragma unroll
  for (int kl = 0; kl < 2; ++kl) {
#pragma unroll
    for (int np = 0; np < kNP1; ++np) {
      const sycl::uint4 b = slot[(kl * kNP1 + np) * 32 + lane];
      h[2 * np].mma(a[kl], b.x(), b.y(), item_ct1);
      h[2 * np + 1].mma(a[kl], b.z(), b.w(), item_ct1);
    }
  }
}

// GELU exacte du graphe : x · (erf(x / √2) + 1) · 0,5.
__dpct_inline__ float half_round(float v) {
  return sycl::vec<sycl::half, 1>(sycl::vec<float, 1>(v).convert<sycl::half, sycl::rounding_mode::rte>()[0])
      .convert<float, sycl::rounding_mode::automatic>()[0];
}

template <Acc A>
__dpct_inline__ float gelu(float v) {
  if constexpr (A == Acc::kF16) {
    // Approximation 7.1.25 d'Abramowitz–Stegun avec les frontières FP16 du moteur de référence.
    const float z = half_round(v * 0.70703125F);
    const float denom = sycl::fma(sycl::fabs(z), 0.470470011F, 1.F);
    float t, exp;
    t = 1 / denom;
    const float power = (z * z) * (-1.4426950216F);
    exp = sycl::pow(2, power);
    const float polynomial = sycl::fma(t, sycl::fma(t, -0.7478556037F, 0.09587980062F), -0.3480240107F);
    const float error_function = sycl::copysign(sycl::fma(t * polynomial, exp, 1.F), (float)z);
    return half_round(.5F * v) * half_round(1.F + half_round(error_function));
  }
  return 0.5F * v * (1.F + sycl::erf(v * kInvSqrt2));
}

__dpct_inline__ std::uint32_t pack_half2(float lo, float hi) {
  const sycl::half2 h = rn::to_half2(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

// GELU de H, arrondie en FP16, rangée dans les fragments A de H · W2 : le pas k j prend les tuiles 2j (canaux
// k 2t, 2t + 1 : a0 ligne g, a1 ligne g + 8) et 2j + 1 (canaux k 2t + 8, 2t + 9 : a2, a3).
template <Acc A>
__dpct_inline__ void gelu_stage(const rn::Frag<A> (&h)[2 * kNP1], int j, std::uint32_t (&a)[4]) {
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const sycl::float2 lo = h[2 * j + half].pair(0), hi = h[2 * j + half].pair(1);
    a[2 * half] = pack_half2(gelu<A>(lo.x()), gelu<A>(lo.y()));
    a[2 * half + 1] = pack_half2(gelu<A>(hi.x()), gelu<A>(hi.y()));
  }
}

template <Acc A>
__dpct_inline__ void gelu_to_a(const rn::Frag<A> (&h)[2 * kNP1], std::uint32_t (&a)[kK2][4]) {
#pragma unroll
  for (int j = 0; j < kK2; ++j)
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const sycl::float2 lo = h[2 * j + half].pair(0), hi = h[2 * j + half].pair(1);
      a[j][2 * half] = pack_half2(gelu<A>(lo.x()), gelu<A>(lo.y()));
      a[j][2 * half + 1] = pack_half2(gelu<A>(hi.x()), gelu<A>(hi.y()));
    }
}

// Un étage de W2 : O += GELU(H)[pas k j] · W2.
template <Acc A>
__dpct_inline__ void gemm2_stage(rn::Frag<A> (&o)[kTiles], const std::uint32_t (&a)[4],
                                 const sycl::uint4* slot, int lane, const sycl::nd_item<3>& item_ct1) {
#pragma unroll
  for (int np = 0; np < kNP2; ++np) {
    const sycl::uint4 b = slot[np * 32 + lane];
    o[2 * np].mma(a, b.x(), b.y(), item_ct1);
    o[2 * np + 1].mma(a, b.z(), b.w(), item_ct1);
  }
}

// Une tranche cachée : 8 étages de W1, la GELU, 4 étages de W2.
template <int Threads, Acc A>
/*
DPCT1110:8: The total declared local variable size in device function chunk exceeds 128 bytes and may cause
high register pressure. Consult with your hardware vendor to find the total register size available and adjust
the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void chunk(rn::Frag<A> (&o)[kTiles], Ring& ring, int& q, std::uint32_t a_base, int lane,
                           const sycl::nd_item<3>& item_ct1) {
  rn::Frag<A> h[2 * kNP1];
#pragma unroll
  for (int nt = 0; nt < 2 * kNP1; ++nt) h[nt].clear();
#pragma unroll
  for (int i = 0; i < kW1Stages; ++i) {
    gemm1_stage<A>(h, a_base, acquire<Threads>(ring, q++, item_ct1), i, lane, item_ct1);
    if ((i & 1) != 0) {
#pragma unroll
      for (int nt = 0; nt < 2 * kNP1; ++nt) h[nt].promote();
    }
  }
  std::uint32_t a[kK2][4];
  gelu_to_a<A>(h, a);
#pragma unroll
  for (int j = 0; j < kK2; ++j)
      gemm2_stage<A>(o, a[j], acquire<Threads>(ring, q++, item_ct1), lane, item_ct1);
#pragma unroll
  for (int nt = 0; nt < kTiles; ++nt) o[nt].promote();
}

template <int Threads, Acc A>
__dpct_inline__ void paired_gemm2(rn::Frag<A> (&o)[kTiles], const rn::Frag<A> (&h)[2 * kNP1], Ring& ring,
                                  int& q, int lane, const sycl::nd_item<3>& item_ct1) {
#pragma unroll
  for (int j = 0; j < kK2; j += 2) {
    std::uint32_t a[4];
    gelu_stage(h, j, a);
    const auto* slot = acquire_wide<Threads>(ring, q++, item_ct1);
    gemm2_stage(o, a, slot, lane, item_ct1);
    gelu_stage(h, j + 1, a);
    gemm2_stage(o, a, slot + kStageVec, lane, item_ct1);
  }
}

// Deux tranches cachées partagent chaque ldmatrix de X. Les sommes de W1 restent indépendantes et W2
// consomme toujours les deux tranches de gauche à droite. Sa GELU libère H un pas K à la fois.
template <int Threads, Acc A>
/*
DPCT1110:9: The total declared local variable size in device function chunk_pair exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void chunk_pair(rn::Frag<A> (&o)[kTiles], Ring& ring, int& q, std::uint32_t a_base, int lane,
                                const sycl::nd_item<3>& item_ct1) {
  rn::Frag<A> h0[2 * kNP1], h1[2 * kNP1];
#pragma unroll
  for (int nt = 0; nt < 2 * kNP1; ++nt) {
    h0[nt].clear();
    h1[nt].clear();
  }
#pragma unroll
  for (int i = 0; i < kW1Stages; ++i) {
    const auto* first = acquire_wide<Threads>(ring, q++, item_ct1);
    InputStage a;
    load_input_stage(a, a_base, i, item_ct1);
    gemm1_stage(h0, a, first, lane, item_ct1);
    gemm1_stage(h1, a, first + kStageVec, lane, item_ct1);
  }
  paired_gemm2<Threads>(o, h0, ring, q, lane, item_ct1);
  paired_gemm2<Threads>(o, h1, ring, q, lane, item_ct1);
}

// Somme des quatre fils d'une ligne (même g = lane / 4).
__dpct_inline__ float quad_sum(float v, const sycl::nd_item<3>& item_ct1) {
  /*
  DPCT1096:43: The right-most dimension of the work-group used in the SYCL kernel that calls this function may
  be less than "32". The function "dpct::permute_sub_group_by_xor" may return an unexpected result on the CPU
  device. Modify the size of the work-group to ensure that the value of the right-most dimension is a multiple
  of "32".
  */
  v += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), v, 1);
  /*
  DPCT1096:44: The right-most dimension of the work-group used in the SYCL kernel that calls this function may
  be less than "32". The function "dpct::permute_sub_group_by_xor" may return an unexpected result on the CPU
  device. Modify the size of the work-group to ensure that the value of the right-most dimension is a multiple
  of "32".
  */
  return v + dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), v, 2);
}

// LayerNorm et résiduel des 16 lignes du warp, en place dans la tuile x (mémoire partagée), puis l'écriture
// des lignes entières. Moyenne, puis variance des écarts (deux passages sur les registres), en f32.
template <Acc A>
/*
DPCT1110:10: The total declared local variable size in device function finish_rows exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void finish_rows(const rn::Frag<A> (&o)[kTiles], sycl::half* s, const Params& p, long t0,
                                 int warp, int lane, const sycl::nd_item<3>& item_ct1) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float sum = 0.F;
#pragma unroll
    for (int nt = 0; nt < kTiles; ++nt) {
      const sycl::float2 v = o[nt].pair(h);
      sum += v.x() + v.y();
    }
    const float mean = quad_sum(sum, item_ct1) * (1.F / kChannels);
    float sq = 0.F;
#pragma unroll
    for (int nt = 0; nt < kTiles; ++nt) {
      const sycl::float2 v = o[nt].pair(h);
      sq += (v.x() - mean) * (v.x() - mean) + (v.y() - mean) * (v.y() - mean);
    }
    const float r = sycl::rsqrt(quad_sum(sq, item_ct1) * (1.F / kChannels) + p.eps);
    sycl::half* row = s + (warp * kRows + g + 8 * h) * kLdx;
#pragma unroll
    for (int nt = 0; nt < kTiles; ++nt) {
      const int ch = nt * 8 + 2 * t;
      const sycl::float2 v = o[nt].pair(h);
      /*
      DPCT1098:26: The '*' expression is used instead of the __ldg call. These two expressions do not provide
      the exact same functionality. Check the generated code for potential precision and/or performance
      issues.
      */
      const sycl::float2 gm = *(p.gamma + ch);
      /*
      DPCT1098:27: The '*' expression is used instead of the __ldg call. These two expressions do not provide
      the exact same functionality. Check the generated code for potential precision and/or performance
      issues.
      */
      const sycl::float2 bt = *(p.beta + ch);
      auto* at = reinterpret_cast<sycl::half2*>(row + ch);
      const sycl::float2 x = (*at).template convert<float, sycl::rounding_mode::automatic>();
      if constexpr (A == Acc::kF16) {
        // La normalisation et l'affine reviennent séparément en Half avant le résiduel.
        const float nx = half_round((v.x() - mean) * r);
        const float ny = half_round((v.y() - mean) * r);
        *at = rn::to_half2(x.x() + half_round(sycl::fma((float)nx, (float)(gm.x()), (float)(bt.x()))),
                           x.y() + half_round(sycl::fma((float)ny, (float)(gm.y()), (float)(bt.y()))));
      } else {
        *at = rn::to_half2(x.x() + ((v.x() - mean) * r * gm.x() + bt.x()),
                           x.y() + ((v.y() - mean) * r * gm.y() + bt.y()));
      }
    }
  }
  sycl::group_barrier(item_ct1.get_sub_group());
  constexpr int kChunks = kChannels / 8;
  for (int i = lane; i < kRows * kChunks; i += 32) {
    const int r = i / kChunks, c = i - r * kChunks;
    const long token = t0 + warp * kRows + r;
    if (token >= p.tokens) continue;
    *reinterpret_cast<sycl::uint4*>(p.out + token * kChannels + c * 8) =
        *reinterpret_cast<const sycl::uint4*>(s + (warp * kRows + r) * kLdx + c * 8);
  }
}

// La part blockIdx.y de O, en f32, vers partial (splits > 1).
template <Acc A>
__dpct_inline__ void spill_rows(const rn::Frag<A> (&o)[kTiles], const Params& p, long t0, int warp, int lane,
                                const sycl::nd_item<3>& item_ct1) {
  const int g = lane >> 2, t = lane & 3;
  float* base = p.partial + static_cast<long>(item_ct1.get_group(1)) * p.tokens * kChannels + 2 * t;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const long token = t0 + warp * kRows + g + 8 * h;
    if (token >= p.tokens) continue;
#pragma unroll
    for (int nt = 0; nt < kTiles; ++nt)
      *reinterpret_cast<sycl::float2*>(base + token * kChannels + nt * 8) = o[nt].pair(h);
  }
}

// Une couche du MLP sur 16 · Warps jetons (blockIdx.x), pour les tranches cachées de la part blockIdx.y.
template <int Warps, Acc A, bool Paired = false>
/*
DPCT1110:11: The total declared local variable size in device function mlp_kernel exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void mlp_kernel(Params p, const sycl::nd_item<3>& item_ct1, uint8_t* dpct_local) {
  static_assert(Warps == 4 || Warps == 8, "64 ou 128 jetons par bloc");
  using B = Block<Warps>;
  constexpr int kGroupsPerChunk = kChunkStages / (Paired ? 2 : 1);
  auto smem_raw = (unsigned char*)dpct_local;
  auto* s = reinterpret_cast<sycl::half*>(smem_raw);
  const int warp = static_cast<int>(item_ct1.get_local_id(2)) >> 5,
            lane = static_cast<int>(item_ct1.get_local_id(2)) & 31;
  const long t0 = static_cast<long>(item_ct1.get_group(2)) * B::kTokens;
  const int chunks = p.hidden / kHiddenTile;
  const int c0 = static_cast<int>(item_ct1.get_group(1)) * chunks / p.splits;
  const int c1 = (static_cast<int>(item_ct1.get_group(1)) + 1) * chunks / p.splits;

  load_tokens<B::kThreads, B::kTokens>(s, p, t0, item_ct1);
  cp_async_commit();
  Ring ring{.w = p.w,
            .slots = reinterpret_cast<sycl::uint4*>(smem_raw + B::kTileBytes),
            .next = c0 * kGroupsPerChunk,
            .end = c1 * kGroupsPerChunk};
  if constexpr (Paired) {
    issue_wide<B::kThreads>(ring, item_ct1);
  } else {
    issue<B::kThreads>(ring, item_ct1);
    issue<B::kThreads>(ring, item_ct1);
  }

  const std::uint32_t a_base =
      rn::smem_u32(s) +
      static_cast<std::uint32_t>(((warp * kRows + (lane & 15)) * kLdx + (lane >> 4) * 8) * 2);
  rn::Frag<A> o[kTiles];
#pragma unroll
  for (int nt = 0; nt < kTiles; ++nt) o[nt].clear();
  int q = c0 * kGroupsPerChunk;
  if constexpr (Paired) {
#pragma unroll 1
    for (int c = c0; c < c1; c += 2) chunk_pair<B::kThreads>(o, ring, q, a_base, lane, item_ct1);
  } else {
#pragma unroll 1
    for (int c = c0; c < c1; ++c) chunk<B::kThreads, A>(o, ring, q, a_base, lane, item_ct1);
  }
  if (p.splits > 1) {
    spill_rows<A>(o, p, t0, warp, lane, item_ct1);
    return;
  }
  // La sortie de W2 est Half à l'entrée de la LayerNorm TensorRT, après l'accumulation entière.
  if constexpr (A != Acc::kF16) {
#pragma unroll
    for (auto& tile : o) {
#pragma unroll
      for (float& value : tile.r)
          value = sycl::vec<sycl::half, 1>(
                      sycl::vec<float, 1>(value).convert<sycl::half, sycl::rounding_mode::rte>()[0])
                      .convert<float, sycl::rounding_mode::automatic>()[0];
    }
  }
  finish_rows<A>(o, s, p, t0, warp, lane, item_ct1);
}

// Auto generated SYCL kernel wrapper used to migration kernel function pointer.
template <int Warps, Acc A, bool Paired = false>
void mlp_kernel_wrapper(Params p) {
  sycl::queue queue = *dpct::kernel_launcher::_que;
  unsigned int localMemSize = dpct::kernel_launcher::_local_mem_size;
  sycl::nd_range<3> nr = dpct::kernel_launcher::_nr;

  dpct::has_capability_or_fail(queue.get_device(), {sycl::aspect::fp16});

  queue.submit([&](sycl::handler& cgh) {
    sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(sycl::range<1>(localMemSize), cgh);

    cgh.parallel_for(nr, [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
      mlp_kernel<Warps, A, Paired>(p, item_ct1,
                                   dpct_local_acc_ct1.get_multi_ptr<sycl::access::decorated::no>().get());
    });
  });
}

// La fin d'une couche à couche cachée découpée : un warp par jeton, quatre canaux par fil. Somme des parts
// dans l'ordre, LayerNorm (deux passages), résiduel, arrondi FP16.
/*
DPCT1110:12: The total declared local variable size in device function finish_kernel exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void finish_kernel(Params p, const sycl::nd_item<3>& item_ct1) {
  const long token = static_cast<long>(item_ct1.get_group(2)) * 8 + (item_ct1.get_local_id(2) >> 5);
  const int lane = static_cast<int>(item_ct1.get_local_id(2)) & 31;
  if (token >= p.tokens) return;
  const long at = token * kChannels + 4 * lane;
  sycl::float4 v = sycl::float4(0.F, 0.F, 0.F, 0.F);
  for (int k = 0; k < p.splits; ++k) {
    const sycl::float4 part =
        *reinterpret_cast<const sycl::float4*>(p.partial + k * p.tokens * kChannels + at);
    v.x() += part.x(), v.y() += part.y(), v.z() += part.z(), v.w() += part.w();
  }
  v.x() =
      sycl::vec<sycl::half, 1>(sycl::vec<float, 1>(v.x()).convert<sycl::half, sycl::rounding_mode::rte>()[0])
          .convert<float, sycl::rounding_mode::automatic>()[0];
  v.y() =
      sycl::vec<sycl::half, 1>(sycl::vec<float, 1>(v.y()).convert<sycl::half, sycl::rounding_mode::rte>()[0])
          .convert<float, sycl::rounding_mode::automatic>()[0];
  v.z() =
      sycl::vec<sycl::half, 1>(sycl::vec<float, 1>(v.z()).convert<sycl::half, sycl::rounding_mode::rte>()[0])
          .convert<float, sycl::rounding_mode::automatic>()[0];
  v.w() =
      sycl::vec<sycl::half, 1>(sycl::vec<float, 1>(v.w()).convert<sycl::half, sycl::rounding_mode::rte>()[0])
          .convert<float, sycl::rounding_mode::automatic>()[0];
  float sum = v.x() + v.y() + v.z() + v.w();
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) sum += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), sum, m);
  const float mean = sum * (1.F / kChannels);
  const float dx = v.x() - mean, dy = v.y() - mean, dz = v.z() - mean, dw = v.w() - mean;
  float sq = dx * dx + dy * dy + dz * dz + dw * dw;
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) sq += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), sq, m);
  const float r = sycl::rsqrt(sq * (1.F / kChannels) + p.eps);
  /*
  DPCT1098:28: The '*' expression is used instead of the __ldg call. These two expressions do not provide the
  exact same functionality. Check the generated code for potential precision and/or performance issues.
  */
  const sycl::float4 gm = *(reinterpret_cast<const sycl::float4*>(p.gamma) + lane);
  /*
  DPCT1098:29: The '*' expression is used instead of the __ldg call. These two expressions do not provide the
  exact same functionality. Check the generated code for potential precision and/or performance issues.
  */
  const sycl::float4 bt = *(reinterpret_cast<const sycl::float4*>(p.beta) + lane);
  /*
  DPCT1098:30: The '*' expression is used instead of the __ldg call. These two expressions do not provide the
  exact same functionality. Check the generated code for potential precision and/or performance issues.
  */
  const sycl::uint2 xr = *(p.x + at);
  const sycl::float2 x01 = rn::half_pair(xr.x()), x23 = rn::half_pair(xr.y());
  sycl::uint2 w;
  w.x() = pack_half2(x01.x() + (dx * r * gm.x() + bt.x()), x01.y() + (dy * r * gm.y() + bt.y()));
  w.y() = pack_half2(x23.x() + (dz * r * gm.z() + bt.z()), x23.y() + (dw * r * gm.w() + bt.w()));
  *reinterpret_cast<sycl::uint2*>(p.out + at) = w;
}

}  // namespace kirari::gpu::cuda::gmflow_mlp
