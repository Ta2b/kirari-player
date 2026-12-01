#pragma once
// Noyaux du RIFE natif (--rife-native, docs/rife-natif.md) : une famille de convolutions mma.sync FP16, de la
// même facture que celle du SPAN natif (span_native16_kernels.cuh) mais aux formes de RIFE : canaux d'entrée
// pris par tranches de Kc (la tuile d'entrée et son halo tiennent sous 48 Ko), canaux de sortie par tuiles de
// CT (blockIdx.z), pas 1 ou 2, et la transposée 4 × 4 de pas 2 vue comme quatre convolutions 2 × 2, une par
// phase de sortie (blockIdx.z). Sommes (Acc) en f16 (le débit plein des tensor cores des GeForce), en f32
// (moitié du débit sur GeForce), ou mixtes : chaque prise sommée en f16, les prises entre elles en f32.
// sm_80 et après : mma m16n8k16 ; sm_75 (Turing) : deux m16n8k8, mêmes fragments.
//
// Un bloc de 4 warps calcule Rows lignes par warp sur 32 colonnes. La fin passe par la mémoire partagée :
// biais ajouté, arrondi FP16, puis à l'écriture en lignes entières l'addition résiduelle et l'activation
// (pente négative par canal : LeakyRelu, PRelu, Relu). En pas 2, la tuile d'entrée est rangée colonnes paires
// puis impaires : les 16 lignes d'un fragment A restent des pixels voisins en mémoire partagée, sans conflit
// de banques. Quand la grille ne remplit pas la carte (les blocs grossiers), K est découpé (ksplit) : chaque
// bloc somme une part des prises × tranches en f32 dans partial, et reduce_kernel finit la couche. Le GridNet
// de GMFSS (docs/gmfss-natif.md) ajoute un PReLU à la lecture (in_slope), sur la tuile en mémoire partagée.
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <cstdint>
#include <type_traits>

namespace kirari::gpu::cuda::rife_native {

inline constexpr int kWarps = 4;
inline constexpr int kThreads = kWarps * 32;
inline constexpr int kTW = 32;

// Entrée : NHWC FP16 au pas in_ld, ou (kImage) trois plans FP16 d'une image, complétés à 16 canaux nuls.
enum class In : int { kNhwc, kImage, kBlocked8 };
// Sortie : NHWC au pas out_ld (kNhwc) ; la phase (py, px) d'une transposée, NHWC deux fois plus grande
// (kPhase) ; ou la transposée de l'encodeur en 16 canaux phase · 4 + c, rangés en quatre plans deux fois plus
// grands (kPlanes4).
enum class Out : int { kNhwc, kPhase, kPlanes4 };

struct Params {
  const sycl::half* in = nullptr;  // NHWC, ou plans (kImage)
  int in_ld = 0;               // canaux par pixel de in
  long in_plane = 0;           // kImage : éléments d'un plan
  int ih = 0, iw = 0;          // taille de l'entrée
  sycl::half* out = nullptr;
  int out_ld = 0;                // canaux par pixel ; 4 pour l’encodeur par pixel
  int out_ch = 0;                // canaux écrits : les canaux de rembourrage au-delà ne le sont pas
  long out_plane = 0;            // kPlanes4 : éléments d'un plan de sortie
  int oh = 0, ow = 0;            // grille de la convolution (avant le doublement d'une transposée)
  const sycl::uint4* w = nullptr;  // poids rangés (pack), un paquet par blockIdx.z
  const float* bias = nullptr;   // tous les canaux de la grille z (tuile · CT + n)
  const float* slope = nullptr;  // nul : pas d'activation
  const sycl::half* skip = nullptr;  // résiduel : NHWC au pas skip_ld, même grille que la sortie
  int skip_ld = 0;
  int cin = 0;               // multiple de Kc
  int tiles = 1;             // tuiles de sortie par phase
  int ksplit = 1;            // parts de K (blockIdx.z = paquet · ksplit + part)
  float* partial = nullptr;  // ksplit > 1 : [ksplit][oh · ow][canaux de la grille z], f32
  float in_slope = 1.F;      // PReLU de l'entrée, appliqué à la tuile chargée (1 : aucun) ; l'image aussi
};

// Un lot d'images (TemporalFix : les six appuis) : blockIdx.z = image · (grille z par image) + reste,
// chaque image à in_batch, out_batch et skip_batch éléments de la précédente ; partial :
// [batch][ksplit][oh · ow][canaux]. À part de Params : les noyaux de RIFE gardent leurs registres.
struct BatchParams : Params {
  int batch = 1;
  long in_batch = 0;
  long out_batch = 0;
  long skip_batch = 0;
};
template <bool Batch>
using ParamsOf = std::conditional_t<Batch, BatchParams, Params>;

// Les adresses de l'image img du lot ; width : canaux de la grille z d'une image (sommes partielles).
__dpct_inline__ void select_image(BatchParams& p, int img, long width) {
  if (img == 0) return;
  p.in += img * p.in_batch;
  p.out += img * p.out_batch;
  if (p.skip != nullptr) p.skip += img * p.skip_batch;
  if (p.partial != nullptr) p.partial += img * p.ksplit * static_cast<long>(p.oh) * p.ow * width;
}

// Hauteur et largeur de la tuile d'entrée (halo compris), et octets de mémoire partagée.
template <int KH, int S, int Rows>
struct Geometry {
  static constexpr int kTH = kWarps * Rows;
  static constexpr int kIR = (kTH - 1) * S + KH;
  static constexpr int kIC = (kTW - 1) * S + KH;
  static constexpr int kEven = (kIC + 1) / 2;  // pas 2 : colonnes paires, puis impaires à partir d'ici
};

// La colonne en mémoire partagée de la colonne c de la tuile d'entrée.
template <int S, int IC>
__dpct_inline__ int smem_col(int c) {
  if constexpr (S == 1) {
    return c;
  } else {
    return (c & 1) != 0 ? (IC + 1) / 2 + (c >> 1) : c >> 1;
  }
}

constexpr int smem_bytes(int kc, int ct, int kh, int s, int rows) {
  const int th = kWarps * rows;
  const int in = ((th - 1) * s + kh) * ((kTW - 1) * s + kh) * (kc + 8) * 2;
  const int out = th * kTW * (ct + 8) * 2;
  return in > out ? in : out;
}

__dpct_inline__ std::uint32_t smem_u32(const void* p) {
  return static_cast<std::uint32_t>(__cvta_generic_to_shared(p));
}

// Copie de 16 octets vers la mémoire partagée (zéros si !ok) : cp.async dès sm_80, chargement puis écriture
// sur sm_75.
__dpct_inline__ void cp_async16(std::uint32_t dst, const void* src, bool ok) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 800
  /*
  DPCT1053:0: Migration of device assembly code is not supported.
  */
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0));
#else
  const uint4 v = ok ? __ldg(static_cast<const uint4*>(src)) : make_uint4(0U, 0U, 0U, 0U);
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
#endif
}
__dpct_inline__ void cp_async_wait_all() {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 800
  /*
  DPCT1026:1: The call to "cp.async.commit_group;
cp.async.wait_group 0;
" was removed because current "cp.async" is migrated to synchronous copy operation. You may need to adjust the
code to tune the performance.
  */

#endif
}

__dpct_inline__ void ldmatrix4(std::uint32_t (&a)[4], std::uint32_t addr, const sycl::nd_item<3>& item_ct1) {
  dpct::experimental::matrix::ldmatrix((uintptr_t)addr, &a[0], &a[1], &a[2], &a[3]);
}

// Les sommes d'une couche : f16, mixtes (f16 dans une prise, f32 d'une prise à l'autre), f32.
enum class Acc : int { kF16, kMixed, kF32 };

// d += a · b en f16 (deux mots : ligne g puis g + 8, colonnes 2t et 2t + 1). mma de m16n8k16 ; sur sm_75,
// deux m16n8k8 (a0 a1 / b0 : k 0-7 ; a2 a3 / b1 : k 8-15).
__dpct_inline__ void mma_f16(std::uint32_t (&d)[2], const std::uint32_t (&a)[4], std::uint32_t b0,
                             std::uint32_t b1, const sycl::nd_item<3>& item_ct1) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 800
  {
    volatile void* d_mat_frag_ct1[2] = {&d[0], &d[1]};
    sycl::vec<uint32_t, 4> a_mat_frag_ct1(a[0], a[1], a[2], a[3]);
    sycl::vec<uint32_t, 2> b_mat_frag_ct1(b0, b1);
    sycl::vec<uint32_t, 2> c_mat_frag_ct1(d[0], d[1]);
    dpct::experimental::matrix::mma<16, 8, 16, sycl::half, sycl::half>(
        reinterpret_cast<volatile void**>(d_mat_frag_ct1), &a_mat_frag_ct1, &b_mat_frag_ct1, &c_mat_frag_ct1);
  }
#else
  asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(b0));
  asm("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
}

__dpct_inline__ sycl::float2 half_pair(std::uint32_t bits) {
  sycl::half2 v;
  *reinterpret_cast<std::uint32_t*>(&v) = bits;
  return v.template convert<float, sycl::rounding_mode::automatic>();
}

// Accumulateur d'une tuile m16n8 : 2 mots (4 demi-flottants) en f16, 4 flottants en f32, les deux en mixte.
// promote() finit une prise (rien hors du mixte) ; pair(h) : h = 0, ligne g, colonnes 2t et 2t + 1 ; h = 1,
// ligne g + 8.
template <Acc A>
struct Frag;
template <>
struct Frag<Acc::kF16> {
  std::uint32_t r[2];
  __dpct_inline__ void clear() { r[0] = r[1] = 0U; }
  __dpct_inline__ void mma(const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1,
                           const sycl::nd_item<3>& item_ct1) {
    mma_f16(r, a, b0, b1, item_ct1);
  }
  __dpct_inline__ void promote() {}
  __dpct_inline__ sycl::float2 pair(int h) const { return half_pair(r[h]); }
};
// Mixte : la prise s'accumule en f16 dans part (Kc produits au plus, au débit plein), puis s'ajoute en f32 à
// r. L'arrondi f16 ne porte que sur la somme d'une prise, pas sur les 9 · cin produits de la couche.
template <>
struct Frag<Acc::kMixed> {
  float r[4];
  std::uint32_t part[2];
  __dpct_inline__ void clear() {
    r[0] = r[1] = r[2] = r[3] = 0.F;
    part[0] = part[1] = 0U;
  }
  __dpct_inline__ void mma(const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1,
                           const sycl::nd_item<3>& item_ct1) {
    mma_f16(part, a, b0, b1, item_ct1);
  }
  __dpct_inline__ void promote() {
    const sycl::float2 lo = half_pair(part[0]), hi = half_pair(part[1]);
    r[0] += lo.x(), r[1] += lo.y(), r[2] += hi.x(), r[3] += hi.y();
    part[0] = part[1] = 0U;
  }
  __dpct_inline__ sycl::float2 pair(int h) const { return sycl::float2(r[2 * h], r[2 * h + 1]); }
};
template <>
struct Frag<Acc::kF32> {
  float r[4];
  __dpct_inline__ void clear() { r[0] = r[1] = r[2] = r[3] = 0.F; }
  __dpct_inline__ void mma(const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1,
                           const sycl::nd_item<3>& item_ct1) {
#if defined(DPCT_COMPATIBILITY_TEMP) && DPCT_COMPATIBILITY_TEMP >= 800
    {
      volatile void* d_mat_frag_ct1[4] = {&r[0], &r[1], &r[2], &r[3]};
      sycl::vec<uint32_t, 4> a_mat_frag_ct1(a[0], a[1], a[2], a[3]);
      sycl::vec<uint32_t, 2> b_mat_frag_ct1(b0, b1);
      sycl::vec<float, 4> c_mat_frag_ct1(r[0], r[1], r[2], r[3]);
      dpct::experimental::matrix::mma<16, 8, 16, sycl::half, float>(
          reinterpret_cast<volatile void**>(d_mat_frag_ct1), &a_mat_frag_ct1, &b_mat_frag_ct1,
          &c_mat_frag_ct1);
    }
#else
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(r[0]), "+f"(r[1]), "+f"(r[2]), "+f"(r[3])
        : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(r[0]), "+f"(r[1]), "+f"(r[2]), "+f"(r[3])
        : "r"(a[2]), "r"(a[3]), "r"(b1));
#endif
  }
  __dpct_inline__ void promote() {}
  __dpct_inline__ sycl::float2 pair(int h) const { return sycl::float2(r[2 * h], r[2 * h + 1]); }
};

// Deux valeurs en FP16, bornées au plus grand fini : une somme f16 débordée ne sort pas en infini.
__dpct_inline__ sycl::half2 to_half2(float lo, float hi) {
  constexpr float kMax = 65504.F;
  return sycl::float2(sycl::fmax(sycl::fmin(lo, kMax), -kMax), sycl::fmax(sycl::fmin(hi, kMax), -kMax))
      .convert<sycl::half, sycl::rounding_mode::rte>();
}

// La tranche [c0, c0 + Kc) de la tuile d'entrée en mémoire partagée, au pas Kc + 8 : kIR × kIC pixels dont
// l'origine est (y0, x0) ; zéros hors de l'image.
template <int Kc, int S, int IR, int IC, bool Blocked8 = false>
__dpct_inline__ void load_nhwc(sycl::half* s, const Params& p, int c0, int y0, int x0,
                               const sycl::nd_item<3>& item_ct1) {
  constexpr int kChunks = Kc / 8, kLds = Kc + 8;
  const std::uint32_t base = smem_u32(s);
  for (int i = static_cast<int>(item_ct1.get_local_id(2)); i < IR * IC * kChunks; i += kThreads) {
    const int q = i / kChunks, c = i - q * kChunks;
    const int r = q / IC, col = q - r * IC;
    const int y = y0 + r, x = x0 + col;
    const bool ok = y >= 0 && y < p.ih && x >= 0 && x < p.iw;
    const long pixel = static_cast<long>(y) * p.iw + x;
    const long src = Blocked8 ? ((c0 / 8 + c) * p.in_plane + pixel) * 8 : pixel * p.in_ld + c0 + c * 8;
    const sycl::half* from = ok ? p.in + src : p.in;
    const int at = r * IC + smem_col<S, IC>(col);
    cp_async16(base + static_cast<std::uint32_t>((at * kLds + c * 8) * 2), from, ok);
  }
}

// PReLU de pente a sur les kPixels pixels de la tranche chargée (pas Kc + 8), en place : le GridNet de GMFSS
// lit une même somme sous deux pentes (gmfss_native_net.cu). Le halo hors de l'image reste nul.
template <int Kc, int kPixels>
__dpct_inline__ void prelu_tile(sycl::half* s, float a, const sycl::nd_item<3>& item_ct1) {
  constexpr int kChunks = Kc / 8, kLds = Kc + 8;
  for (int i = static_cast<int>(item_ct1.get_local_id(2)); i < kPixels * kChunks; i += kThreads) {
    const int q = i / kChunks, c = i - q * kChunks;
    auto* v = reinterpret_cast<sycl::half2*>(s + q * kLds + c * 8);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const sycl::float2 f = v[j].template convert<float, sycl::rounding_mode::automatic>();
      v[j] = sycl::float2(f.x() < 0.F ? f.x() * a : f.x(), f.y() < 0.F ? f.y() * a : f.y())
                 .convert<sycl::half, sycl::rounding_mode::rte>();
    }
  }
}

// Les trois plans d'une image en 16 canaux (3 lus, 13 nuls), au pas 24.
template <int S, int IR, int IC>
__dpct_inline__ void load_image(sycl::half* s, const Params& p, int y0, int x0,
                                const sycl::nd_item<3>& item_ct1) {
  constexpr int kLds = 16 + 8;
  const sycl::half zero = sycl::vec<float, 1>(0.F).convert<sycl::half, sycl::rounding_mode::automatic>()[0];
  for (int q = static_cast<int>(item_ct1.get_local_id(2)); q < IR * IC; q += kThreads) {
    const int r = q / IC, col = q - r * IC;
    const int y = y0 + r, x = x0 + col;
    sycl::half v[3] = {zero, zero, zero};
    if (y >= 0 && y < p.ih && x >= 0 && x < p.iw) {
      const long at = static_cast<long>(y) * p.iw + x;
#pragma unroll
      for (int c = 0; c < 3; ++c) v[c] = p.in[c * p.in_plane + at];
    }
    sycl::half2 lo = sycl::half2(v[0], v[1]);
    sycl::half2 hi = sycl::half2(v[2], zero);
    sycl::uint4* to = reinterpret_cast<sycl::uint4*>(s + (r * IC + smem_col<S, IC>(col)) * kLds);
    to[0] =
        sycl::uint4(*reinterpret_cast<std::uint32_t*>(&lo), *reinterpret_cast<std::uint32_t*>(&hi), 0U, 0U);
    to[1] = sycl::uint4(0U, 0U, 0U, 0U);
  }
}

// Les sommes des prises [t0, t1) d'une tranche : (Kc / 16) pas k par prise, à partir de la tranche q des
// poids rangés. Les fragments B du pas suivant se chargent pendant les mma du pas courant ; Ahead : ceux de
// toute la prise suivante, dès le début de la prise courante (un second jeu de registres). Les poids d'une
// couche large ne tiennent pas dans le L1 et viennent du L2, dont la latence dépasse les mma d'un seul pas ;
// le réglage au chargement choisit, couche par couche, entre l'occupation et la distance. L'ordre des sommes
// est le même. En sommes mixtes, chaque prise finit par son report en f32.
// acc[f][nt] : fragment f (ligne f / 2 du warp, colonnes 16·(f % 2) à + 15), tuile n8 nt.
template <int Kc, int CT, int KH, int S, int Rows, Acc A, bool Ahead = false>
/*
DPCT1110:2: The total declared local variable size in device function accumulate exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void accumulate(Frag<A> (&acc)[Rows * 2][CT / 8], const sycl::half* s, const sycl::uint4* w,
                                int q, int kcs, int t0, int t1, int warp, int lane,
                                const sycl::nd_item<3>& item_ct1) {
  using G = Geometry<KH, S, Rows>;
  constexpr int kLds = Kc + 8, kSub = Kc / 16, kNP = CT / 16, kMF = Rows * 2;
  // ldmatrix.x4 : la lane l donne la ligne l % 16 du fragment (la colonne de sortie), demi-K l / 16. En pas
  // 2, ces 16 colonnes sont voisines dans la moitié paire ou impaire de la tuile.
  const std::uint32_t base =
      smem_u32(s) + static_cast<std::uint32_t>(((lane & 15) * kLds + (lane >> 4) * 8) * 2);
  const sycl::uint4* wl = w + lane;
  const auto fetch = [&](sycl::uint4(&b)[kNP], int tap, int sub) {
    const long ks = static_cast<long>(tap) * kcs + q * kSub + sub;
#pragma unroll
    /*
    DPCT1098:18: The '*' expression is used instead of the __ldg call. These two expressions do not provide
    the exact same functionality. Check the generated code for potential precision and/or performance issues.
    */
    for (int np = 0; np < kNP; ++np) b[np] = *(wl + (ks * kNP + np) * 32);
  };
  // Le pas sub de la prise (dy, col0) : les fragments A depuis la tuile, puis les mma sur les fragments b.
  const auto step = [&](const sycl::uint4(&b)[kNP], int dy, int col0, int sub,
                        const sycl::nd_item<3>& item_ct1) {
    std::uint32_t a[kMF][4];
#pragma unroll
    for (int f = 0; f < kMF; ++f) {
      const int row = (warp * Rows + (f >> 1)) * S + dy;
      const int col = 16 * (f & 1) + col0;
      ldmatrix4(a[f], base + static_cast<std::uint32_t>(((row * G::kIC + col) * kLds + sub * 16) * 2),
                item_ct1);
    }
#pragma unroll
    for (int f = 0; f < kMF; ++f)
#pragma unroll
      for (int np = 0; np < kNP; ++np) {
        acc[f][2 * np].mma(a[f], b[np].x(), b[np].y(), item_ct1);
        acc[f][2 * np + 1].mma(a[f], b[np].z(), b[np].w(), item_ct1);
      }
  };
  const auto promote = [&] {
#pragma unroll
    for (int f = 0; f < kMF; ++f)
#pragma unroll
      for (int nt = 0; nt < CT / 8; ++nt) acc[f][nt].promote();
  };
  if constexpr (Ahead) {
    sycl::uint4 b[kSub][kNP];  // la prise suivante
#pragma unroll
    for (int sub = 0; sub < kSub; ++sub) fetch(b[sub], t0, sub);
#pragma unroll 1
    for (int tap = t0; tap < t1; ++tap) {
      const int dy = tap / KH, dx = tap - dy * KH;
      const int col0 = S == 1 ? dx : ((dx & 1) != 0 ? G::kEven : 0) + (dx >> 1);
      sycl::uint4 cur[kSub][kNP];
#pragma unroll
      for (int sub = 0; sub < kSub; ++sub)
#pragma unroll
        for (int np = 0; np < kNP; ++np) cur[sub][np] = b[sub][np];
      if (tap + 1 < t1)
#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) fetch(b[sub], tap + 1, sub);
#pragma unroll
      for (int sub = 0; sub < kSub; ++sub) step(cur[sub], dy, col0, sub, item_ct1);
      promote();
    }
  } else {
    sycl::uint4 b[kNP];
    fetch(b, t0, 0);
#pragma unroll 1
    for (int tap = t0; tap < t1; ++tap) {
      const int dy = tap / KH, dx = tap - dy * KH;
      const int col0 = S == 1 ? dx : ((dx & 1) != 0 ? G::kEven : 0) + (dx >> 1);
#pragma unroll
      for (int sub = 0; sub < kSub; ++sub) {
        sycl::uint4 next[kNP];
#pragma unroll
        for (int np = 0; np < kNP; ++np) next[np] = b[np];
        if (sub + 1 < kSub)
          fetch(next, tap, sub + 1);
        else if (tap + 1 < t1)
          fetch(next, tap + 1, 0);
        step(b, dy, col0, sub, item_ct1);
#pragma unroll
        for (int np = 0; np < kNP; ++np) b[np] = next[np];
      }
      promote();
    }
  }
}

// Biais de acc vers o (pas CT + 8), arrondi FP16.
template <int CT, int Rows, Acc A>
__dpct_inline__ void stage(const Frag<A> (&acc)[Rows * 2][CT / 8], sycl::half* o, const float* bias, int warp,
                           int lane) {
  constexpr int kLdo = CT + 8;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int f = 0; f < Rows * 2; ++f) {
    const int q0 = (warp * Rows + (f >> 1)) * kTW + 16 * (f & 1) + g;
#pragma unroll
    for (int nt = 0; nt < CT / 8; ++nt) {
      const int ch = nt * 8 + 2 * t;
      /*
      DPCT1098:19: The '*' expression is used instead of the __ldg call. These two expressions do not provide
      the exact same functionality. Check the generated code for potential precision and/or performance
      issues.
      */
      const sycl::float2 b = *(bias + ch);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const sycl::float2 v = acc[f][nt].pair(h);
        *reinterpret_cast<sycl::half2*>(o + (q0 + 8 * h) * kLdo + ch) =
            to_half2(v.x() + b.x(), v.y() + b.y());
      }
    }
  }
}

// Huit canaux d'un pixel : + résiduel, puis activation ; n : premier canal dans la grille de la couche.
__dpct_inline__ sycl::uint4 finish8(sycl::uint4 v, const Params& p, long pixel, int n) {
  std::uint32_t w[4] = {v.x(), v.y(), v.z(), v.w()};
  if (p.skip == nullptr && p.slope == nullptr) return v;
  /*
  DPCT1098:20: The '*' expression is used instead of the __ldg call. These two expressions do not provide the
  exact same functionality. Check the generated code for potential precision and/or performance issues.
  */
  const sycl::uint4 sk = p.skip != nullptr ? *(p.skip + pixel * p.skip_ld + n) : sycl::uint4(0U, 0U, 0U, 0U);
  const std::uint32_t s[4] = {sk.x(), sk.y(), sk.z(), sk.w()};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    sycl::half2 h, k;
    *reinterpret_cast<std::uint32_t*>(&h) = w[j];
    *reinterpret_cast<std::uint32_t*>(&k) = s[j];
    sycl::float2 f = h.template convert<float, sycl::rounding_mode::automatic>();
    const sycl::float2 r = k.template convert<float, sycl::rounding_mode::automatic>();
    f.x() += r.x();
    f.y() += r.y();
    if (p.slope != nullptr) {
      /*
      DPCT1098:21: The '*' expression is used instead of the __ldg call. These two expressions do not provide
      the exact same functionality. Check the generated code for potential precision and/or performance
      issues.
      */
      const sycl::float2 sl = *(p.slope + n + 2 * j);
      f.x() = f.x() < 0.F ? f.x() * sl.x() : f.x();
      f.y() = f.y() < 0.F ? f.y() * sl.y() : f.y();
    }
    h = to_half2(f.x(), f.y());
    w[j] = *reinterpret_cast<std::uint32_t*>(&h);
  }
  return sycl::uint4(w[0], w[1], w[2], w[3]);
}

// La tuile de sortie, depuis la mémoire partagée (pas CT + 8), en lignes entières.
template <int CT, int Rows, Out O>
__dpct_inline__ void store(const sycl::half* o, const Params& p, int ty0, int tx0, int phase, int n0,
                           const sycl::nd_item<3>& item_ct1) {
  constexpr int kTH = kWarps * Rows, kLdo = CT + 8;
  if constexpr (O == Out::kPlanes4) {
    // 16 canaux phase · 4 + c : pour chaque plan c et chaque ligne py, les deux colonnes px d'un mot.
    const int w2 = 2 * p.ow;
    for (int q = static_cast<int>(item_ct1.get_local_id(2)); q < kTH * kTW; q += kThreads) {
      const int y = ty0 + q / kTW, x = tx0 + q % kTW;
      if (y >= p.oh || x >= p.ow) continue;
      const sycl::half* v = o + q * kLdo;
      if (p.out_ld == 4) {
        // Les deux phases horizontales se suivent déjà en mémoire partagée.
        auto* dst = reinterpret_cast<sycl::uint4*>(p.out + 4 * (static_cast<long>(2 * y) * w2 + 2 * x));
        *dst = *reinterpret_cast<const sycl::uint4*>(v);
        dst[w2 / 2] = *reinterpret_cast<const sycl::uint4*>(v + 8);
        continue;
      }
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int py = 0; py < 2; ++py) {
          const sycl::half2 pair = sycl::half2(v[(py * 2) * 4 + c], v[(py * 2 + 1) * 4 + c]);
          *reinterpret_cast<sycl::half2*>(p.out + c * p.out_plane + static_cast<long>(2 * y + py) * w2 +
                                          2 * x) = pair;
        }
    }
  } else {
    constexpr int kChunks = CT / 8;
    const int py = phase >> 1, px = phase & 1;
    for (int i = static_cast<int>(item_ct1.get_local_id(2)); i < kTH * kTW * kChunks; i += kThreads) {
      const int q = i / kChunks, c = i - q * kChunks;
      const int y = ty0 + q / kTW, x = tx0 + q % kTW;
      const int n = n0 + c * 8;
      if (y >= p.oh || x >= p.ow || n >= p.out_ch) continue;
      sycl::uint4 v = *reinterpret_cast<const sycl::uint4*>(o + q * kLdo + c * 8);
      long pixel;
      if constexpr (O == Out::kPhase) {
        pixel = static_cast<long>(2 * y + py) * (2 * p.ow) + 2 * x + px;
      } else {
        pixel = static_cast<long>(y) * p.ow + x;
        v = finish8(v, p, pixel, n);
      }
      *reinterpret_cast<sycl::uint4*>(p.out + pixel * p.out_ld + n) = v;
    }
  }
}

// K découpé : les sommes partielles de ce bloc, en f32, au canal z · CT + n de la grille z, pour la part kz.
template <int CT, int Rows, Acc A, bool Batch = false>
__dpct_inline__ void spill(const Frag<A> (&acc)[Rows * 2][CT / 8], const ParamsOf<Batch>& p, int ty0, int tx0,
                           int z, int kz, int warp, int lane, const sycl::nd_item<3>& item_ct1) {
  const int g = lane >> 2, t = lane & 3;
  const long pixels = static_cast<long>(p.oh) * p.ow;
  long width = static_cast<long>(item_ct1.get_group_range(0));
  if constexpr (Batch) width /= p.batch;
  width = width / p.ksplit * CT;
  float* base = p.partial + kz * pixels * width + static_cast<long>(z) * CT + 2 * t;
#pragma unroll
  for (int f = 0; f < Rows * 2; ++f) {
    const int y = ty0 + warp * Rows + (f >> 1);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int x = tx0 + 16 * (f & 1) + g + 8 * h;
      if (y >= p.oh || x >= p.ow) continue;
      float* at = base + (static_cast<long>(y) * p.ow + x) * width;
#pragma unroll
      for (int nt = 0; nt < CT / 8; ++nt) * reinterpret_cast<sycl::float2*>(at + nt * 8) = acc[f][nt].pair(h);
    }
  }
}

// La fin d'une couche à K découpé : somme des parts, biais, arrondi FP16, puis comme store (résiduel et
// activation, ou la phase d'une transposée). Un fil par pixel et par huit canaux de la grille z (width) ;
// blockIdx.y : l'image du lot (Batch).
template <Out O, bool Batch = false>
/*
DPCT1110:3: The total declared local variable size in device function reduce_kernel exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void reduce_kernel(ParamsOf<Batch> p, int width, const sycl::nd_item<3>& item_ct1) {
  if constexpr (Batch) select_image(p, static_cast<int>(item_ct1.get_group(1)), width);
  const long pixels = static_cast<long>(p.oh) * p.ow;
  const int groups = width / 8;
  const long i =
      static_cast<long>(item_ct1.get_group(2)) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
  if (i >= pixels * groups) return;
  const long pixel = i / groups;
  const int ch = static_cast<int>(i - pixel * groups) * 8;
  const int per_phase = O == Out::kPhase ? width / 4 : width;
  const int phase = ch / per_phase, n = ch - phase * per_phase;
  if (n >= p.out_ch) return;
  float sum[8] = {};
  for (int k = 0; k < p.ksplit; ++k) {
    const auto* from = reinterpret_cast<const sycl::float4*>(p.partial + (k * pixels + pixel) * width + ch);
    const sycl::float4 lo = from[0], hi = from[1];
    sum[0] += lo.x(), sum[1] += lo.y(), sum[2] += lo.z(), sum[3] += lo.w();
    sum[4] += hi.x(), sum[5] += hi.y(), sum[6] += hi.z(), sum[7] += hi.w();
  }
  std::uint32_t w[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const sycl::half2 h = to_half2(sum[2 * j] + p.bias[ch + 2 * j], sum[2 * j + 1] + p.bias[ch + 2 * j + 1]);
    w[j] = *reinterpret_cast<const std::uint32_t*>(&h);
  }
  sycl::uint4 v = sycl::uint4(w[0], w[1], w[2], w[3]);
  long at = pixel;
  if constexpr (O == Out::kPhase) {
    const long y = pixel / p.ow, x = pixel - y * p.ow;
    at = (2 * y + (phase >> 1)) * (2L * p.ow) + 2 * x + (phase & 1);
  } else {
    v = finish8(v, p, pixel, n);
  }
  *reinterpret_cast<sycl::uint4*>(p.out + at * p.out_ld + n) = v;
}

// Les sommes d'un bloc de conv_kernel (ou d'un noyau qui finit autrement) dans acc : la tuile de sortie
// d'origine (ty0, tx0), le paquet z de poids (phase · tiles + tuile), la part kz de K ; s, la mémoire
// partagée de la tuile d'entrée. KH = 3 : 3 × 3 de bord 1, pas S. KH = 2 (S = 1) : la phase z / tiles d'une
// transposée 4 × 4 de pas 2, dont les deux prises par axe sont aux décalages py - 1 et py.
template <int Kc, int CT, int KH, int S, int Rows, In I, Acc A, bool Ahead>
__dpct_inline__ void conv_sums(Frag<A> (&acc)[Rows * 2][CT / 8], sycl::half* s, const Params& p, int ty0,
                               int tx0, int z, int kz, int warp, int lane, const sycl::nd_item<3>& item_ct1) {
  using G = Geometry<KH, S, Rows>;
  const int phase = z / p.tiles;
  const int origin_y = KH == 2 ? (phase >> 1) - 1 : -1;
  const int origin_x = KH == 2 ? (phase & 1) - 1 : -1;
  const int kcs = p.cin / 16;
  const sycl::uint4* w = p.w + static_cast<long>(z) * KH * KH * kcs * (CT / 16) * 32;

#pragma unroll
  for (int f = 0; f < Rows * 2; ++f)
#pragma unroll
    for (int nt = 0; nt < CT / 8; ++nt) acc[f][nt].clear();

  // Les unités de K (tranche · prises + prise) de cette part : [u0, u1).
  constexpr int kTaps = KH * KH;
  const int units = p.cin / Kc * kTaps;
  const int u0 = kz * units / p.ksplit, u1 = (kz + 1) * units / p.ksplit;
#pragma unroll 1
  for (int q = u0 / kTaps; q * kTaps < u1; ++q) {
    /*
    DPCT1118:5: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:23: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    if (q > u0 / kTaps) item_ct1.barrier();  // la tranche d'avant n'est plus lue
    if constexpr (I == In::kImage) {
      load_image<S, G::kIR, G::kIC>(s, p, ty0 * S + origin_y, tx0 * S + origin_x, item_ct1);
    } else {
      load_nhwc<Kc, S, G::kIR, G::kIC, I == In::kBlocked8>(s, p, q * Kc, ty0 * S + origin_y,
                                                           tx0 * S + origin_x, item_ct1);
      cp_async_wait_all();
    }
    /*
    DPCT1118:4: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:22: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();
    if (p.in_slope != 1.F) {
      prelu_tile<Kc, G::kIR * G::kIC>(s, p.in_slope, item_ct1);
      /*
      DPCT1118:6: SYCL group functions and algorithms must be encountered in converged control flow. You may
      need to adjust the code.
      */
      /*
      DPCT1065:24: Consider replacing sycl::nd_item::barrier() with
      sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
      access to global memory.
      */
      item_ct1.barrier();
    }
    const int t0 = u0 > q * kTaps ? u0 - q * kTaps : 0;
    const int t1 = u1 - q * kTaps < kTaps ? u1 - q * kTaps : kTaps;
    accumulate<Kc, CT, KH, S, Rows, A, Ahead>(acc, s, w, q, kcs, t0, t1, warp, lane, item_ct1);
  }
}

// Une convolution (conv_sums), finie dans la mémoire partagée (stage) puis écrite (store), ou ses sommes
// partielles (spill) quand K est découpé. Batch : un lot d'images (BatchParams) ; sans lui, RIFE garde ses
// registres d'avant.
template <int Kc, int CT, int KH, int S, int Rows, In I, Out O, Acc A, bool Ahead = false, bool Batch = false>
/*
DPCT1110:7: The total declared local variable size in device function conv_kernel exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void conv_kernel(ParamsOf<Batch> p, const sycl::nd_item<3>& item_ct1, uint8_t* dpct_local) {
  static_assert(Kc % 16 == 0 && CT % 16 == 0, "canaux par 16");
  static_assert(I != In::kImage || Kc == 16, "l'image tient en une tranche de 16 canaux");
  static_assert(O != Out::kPlanes4 || CT == 16, "la transposée de l'encodeur : 16 canaux");
  auto smem_raw = (unsigned char*)dpct_local;
  auto* s = reinterpret_cast<sycl::half*>(smem_raw);
  const int warp = static_cast<int>(item_ct1.get_local_id(2)) >> 5,
            lane = static_cast<int>(item_ct1.get_local_id(2)) & 31;
  const int ty0 = static_cast<int>(item_ct1.get_group(1)) * kWarps * Rows,
            tx0 = static_cast<int>(item_ct1.get_group(2)) * kTW;
  int zb = static_cast<int>(item_ct1.get_group(0));
  if constexpr (Batch) {
    const int per = static_cast<int>(item_ct1.get_group_range(0)) / p.batch;  // blocs z d'une image du lot
    const int img = zb / per;
    zb -= img * per;
    select_image(p, img, static_cast<long>(per / p.ksplit) * CT);
  }
  const int z = zb / p.ksplit, kz = zb - z * p.ksplit;
  const int phase = z / p.tiles, tile = z - phase * p.tiles;

  Frag<A> acc[Rows * 2][CT / 8];
  conv_sums<Kc, CT, KH, S, Rows, I, A, Ahead>(acc, s, p, ty0, tx0, z, kz, warp, lane, item_ct1);
  if (p.ksplit > 1) {
    spill<CT, Rows, A, Batch>(acc, p, ty0, tx0, z, kz, warp, lane, item_ct1);
    return;
  }
  /*
  DPCT1065:25: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();  // la tuile d'entrée n'est plus lue : la mémoire partagée reçoit la sortie
  const int n0 = tile * CT;
  stage<CT, Rows, A>(acc, s, p.bias + static_cast<long>(phase) * p.tiles * CT + n0, warp, lane);
  /*
  DPCT1065:26: Consider replacing sycl::nd_item::barrier() with
  sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no access
  to global memory.
  */
  item_ct1.barrier();
  store<CT, Rows, O>(s, p, ty0, tx0, phase, n0, item_ct1);
}

}  // namespace kirari::gpu::cuda::rife_native
