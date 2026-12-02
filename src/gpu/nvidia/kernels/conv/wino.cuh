// Sections : Constantes ; Transformées ; Sommes d'une moitié ; Sommes d'un bloc ; Noyau seul.
//
// La 3 × 3 de pas 1, 64 → 64 canaux, par Winograd F(2×2, 3×3) (Lavin et Gray), pour les noyaux de
// kernels/conv : Y = Aᵀ [U ⊙ V] A, U = G g Gᵀ (les poids, rangés une fois au chargement, wino_dense),
// V = Bᵀ d B (chaque tuile 4×4 d'entrée). Seize produits par sortie 2×2 au lieu de trente-six : 2,25 fois
// moins de mma. Le cœur est celui du SPAN natif (nets/span/wino.cuh), aux types de conv.cuh.
//
// wino_sums remplace conv_sums : mêmes accumulateurs (Frag<kF16>, disposition d'accumulate), donc même
// épilogue (stage, store, finish8, l'anneau du GridNet). Le bloc garde sa tuile de 4 · Rows lignes sur 32
// colonnes ; il la charge par passes de quatre lignes de sortie (six lignes de halo, toute l'entrée de 64
// canaux), pour loger les quatre points d'une ligne de V à côté. Les produits U_ξ · V_ξ sont sommés en f16
// (64 termes), les seize points entre eux en f32 selon Aᵀ ; l'arrondi diffère de la convolution directe :
// c'est un cran du mélange (jugé par sa parité), jamais une forme du réglage, qui reste exacte au bit.

#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/conv.cuh"

namespace kirari::gpu::cuda::rife_native::wino {

// --- Constantes ---

inline constexpr int kC = 64;                         // canaux d'entrée et de sortie
inline constexpr int kLd = kC + 8;                    // pas d'un pixel en mémoire partagée, en demi-flottants
inline constexpr int kTaps = 4;                       // côté de d et de V
inline constexpr int kPoints = kTaps * kTaps;         // points ξ de U et de V
inline constexpr int kPassRows = 4;                   // lignes de sortie d'une passe
inline constexpr int kIR = kPassRows + 2;             // lignes d'entrée d'une passe (halo compris)
inline constexpr int kIC = kTW + 2;                   // colonnes d'entrée
inline constexpr int kCols = kTW / 2;                 // tuiles 2×2 par ligne
inline constexpr int kTiles = kPassRows / 2 * kCols;  // tuiles 2×2 d'une passe : deux fragments m16
inline constexpr int kPoint = kTiles * kLd;           // un V_ξ, en demi-flottants
inline constexpr int kInput = kIR * kIC * kLd;        // la tuile d'entrée d'une passe, en demi-flottants
static_assert(kTiles == 32 && kC / 16 == kWarps, "deux fragments m16 de tuiles ; un warp par 16 sorties");

// La passe et une ligne de V, ou la sortie entière (pour la remettre dans la disposition d'accumulate).
constexpr int smem_bytes(int rows) {
  const int in = (kInput + kTaps * kPoint) * 2;
  const int out = kWarps * rows * kTW * kLd * 2;
  return in > out ? in : out;
}
static_assert(smem_bytes(2) <= 48 * 1024, "deux blocs par SM sans réglage de la mémoire partagée");

// --- Transformées ---

// Bᵀ : la ligne p vaut d[first] + sign · d[second] (Bᵀ = [1 0 −1 0 ; 0 1 1 0 ; 0 −1 1 0 ; 0 1 0 −1]).
__device__ __forceinline__ int bt_first(int p) {
  return p == 2 ? 2 : p == 0 ? 0 : 1;
}
__device__ __forceinline__ int bt_second(int p) {
  return p == 3 ? 3 : p == 2 ? 1 : 2;
}
__device__ __forceinline__ float bt_sign(int p) {
  return p == 1 ? 1.F : -1.F;
}
// Aᵀ = [1 1 1 0 ; 0 1 −1 −1] : le poids du point p dans la sortie i.
__device__ __forceinline__ float at_coef(int i, int p) {
  if (i == 0) return p < 3 ? 1.F : 0.F;
  return p == 0 ? 0.F : p == 1 ? 1.F : -1.F;
}

__device__ __forceinline__ uint4 lds128(std::uint32_t addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(addr));
  return v;
}

__device__ __forceinline__ std::uint32_t pack_half2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&h);
}

// Les quatre pixels voisins d'une ligne de d, huit canaux chacun.
struct Row {
  uint4 px[kTaps];
};
__device__ __forceinline__ Row row_at(std::uint32_t tile, int pixel, int chunk) {
  Row row;
#pragma unroll
  for (int x = 0; x < kTaps; ++x)
    row.px[x] = lds128(tile + static_cast<std::uint32_t>(((pixel + x) * kLd + chunk * 8) * 2));
  return row;
}
__device__ __forceinline__ std::uint32_t word(const uint4& v, int j) {
  return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
}

// La ligne p de V (ses quatre points) : les deux lignes de d sont lues une seule fois pour les quatre
// colonnes. Huit fils consécutifs prennent les huit morceaux d'un pixel, rangés par tuile (pas kLd) pour
// ldmatrix.
__device__ __forceinline__ void transform_input(std::uint32_t tile, __half* v, int p) {
  constexpr int kChunks = kC / 8;
  const int r0 = bt_first(p), r1 = bt_second(p);
  const float sr = bt_sign(p);
#pragma unroll 1
  for (int k = 0; k < kTiles * kChunks / kThreads; ++k) {
    const int item = static_cast<int>(threadIdx.x) + k * kThreads;
    const int tl = item / kChunks, c = item - tl * kChunks;
    const int y = 2 * (tl / kCols), x = 2 * (tl % kCols);
    const Row top = row_at(tile, (y + r0) * kIC + x, c);
    const Row bottom = row_at(tile, (y + r1) * kIC + x, c);
#pragma unroll
    for (int q = 0; q < kTaps; ++q) {
      const int c0 = bt_first(q), c1 = bt_second(q);
      const float sc = bt_sign(q);
      std::uint32_t out[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 e00 = half_pair(word(top.px[c0], j)), e01 = half_pair(word(top.px[c1], j));
        const float2 e10 = half_pair(word(bottom.px[c0], j)), e11 = half_pair(word(bottom.px[c1], j));
        out[j] = pack_half2((e00.x + sc * e01.x) + sr * (e10.x + sc * e11.x),
                            (e00.y + sc * e01.y) + sr * (e10.y + sc * e11.y));
      }
      *reinterpret_cast<uint4*>(v + q * kPoint + tl * kLd + c * 8) =
          make_uint4(out[0], out[1], out[2], out[3]);
    }
  }
}

// --- Sommes d'une moitié ---

// Y d'une passe : ya[fragment m de tuiles][sortie i·2 + j][tuile n8][4 valeurs], disposition d'un
// Frag<kF32> (tuiles g et g + 8, sorties 2t et 2t + 1) ; Half, le même en f16, deux valeurs par mot.
using YAcc = float[2][4][2][4];
using Half = std::uint32_t[2][4][2][2];

// M_ξ (la passe, le point) vers les quatre sorties selon Aᵀ ; une somme débordée est bornée (0 · inf ferait
// un NaN). Le warp prend ses 16 sorties : B de U_ξ en __ldg (wl), A de V_ξ par ldmatrix (abase).
__device__ __forceinline__ void add_point(YAcc& ya, std::uint32_t abase, const uint4* wl, int point) {
  constexpr int kKC = kC / 16, kNP = kC / 16;
  Frag<Acc::kF16> mm[2][2];
#pragma unroll
  for (int m = 0; m < 2; ++m) mm[m][0].clear(), mm[m][1].clear();
#pragma unroll
  for (int ks = 0; ks < kKC; ++ks) {
    const uint4 b = __ldg(wl + (point * kKC + ks) * kNP * 32);
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      std::uint32_t a[4];
      ldmatrix4(a, abase + static_cast<std::uint32_t>((m * 16 * kLd + ks * 16) * 2));
      mm[m][0].mma(a, b.x, b.y);
      mm[m][1].mma(a, b.z, b.w);
    }
  }
  const int pp = point >> 2, qq = point & 3;
  float coef[4];
#pragma unroll
  for (int ij = 0; ij < 4; ++ij) coef[ij] = at_coef(ij >> 1, pp) * at_coef(ij & 1, qq);
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float2 f = mm[m][nt].pair(h);
        const float lo = fmaxf(fminf(f.x, 65504.F), -65504.F), hi = fmaxf(fminf(f.y, 65504.F), -65504.F);
#pragma unroll
        for (int ij = 0; ij < 4; ++ij) {
          ya[m][ij][nt][2 * h] += coef[ij] * lo;
          ya[m][ij][nt][2 * h + 1] += coef[ij] * hi;
        }
      }
}

// Y d'une passe dont la tuile est chargée : une préparation et deux barrières par ligne de V, puis en f16.
__device__ __forceinline__ void pass_sums(Half& out, std::uint32_t tile, __half* v, std::uint32_t abase,
                                          const uint4* wl) {
  YAcc ya;
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int ij = 0; ij < 4; ++ij)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int r = 0; r < 4; ++r) ya[m][ij][nt][r] = 0.F;
#pragma unroll 1
  for (int p = 0; p < kTaps; ++p) {
    __syncthreads();  // la tuile est là (premier tour) ; la ligne précédente de V n'est plus lue
    transform_input(tile, v, p);
    __syncthreads();
#pragma unroll 1
    for (int q = 0; q < kTaps; ++q)
      add_point(ya, abase + static_cast<std::uint32_t>(q * kPoint * 2), wl, p * kTaps + q);
  }
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int ij = 0; ij < 4; ++ij)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const __half2 y = to_half2(ya[m][ij][nt][2 * h], ya[m][ij][nt][2 * h + 1]);
          out[m][ij][nt][h] = *reinterpret_cast<const std::uint32_t*>(&y);
        }
}

// Y d'une passe vers o (pas kLd), aux pixels de la tuile du bloc.
__device__ __forceinline__ void put_pass(const Half& yh, __half* o, int pass, int warp, int lane) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int ij = 0; ij < 4; ++ij)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int ty = 2 * pass + m, tx = g + 8 * h;
          const int pixel = (2 * ty + (ij >> 1)) * kTW + 2 * tx + (ij & 1);
          const int ch = warp * 16 + nt * 8 + 2 * t;
          *reinterpret_cast<std::uint32_t*>(o + pixel * kLd + ch) = yh[m][ij][nt][h];
        }
}

// --- Sommes d'un bloc ---

// Les sommes de la tuile (ty0, tx0) dans acc, comme conv_sums<64, 64, 3, 1, Rows, kNhwc, kF16> (sans K
// découpé ; le PReLU de l'entrée compris) ; p.w : les poids de wino_dense rangés par packed_weights. Rend la
// main sans barrière finale, comme conv_sums : l'appelant en pose une avant de réécrire s.
template <int Rows, int RingRows = 0>
__device__ __forceinline__ void wino_sums(Frag<Acc::kF16> (&acc)[Rows * 2][kC / 8], __half* s,
                                          const Params& p, int ty0, int tx0, int warp, int lane) {
  __half* v = s + kInput;
  const std::uint32_t tile = smem_u32(s);
  // ldmatrix.x4 sur V : la lane l donne la tuile l % 16 du fragment, demi-K l / 16.
  const std::uint32_t abase =
      smem_u32(v) + static_cast<std::uint32_t>(((lane & 15) * kLd + (lane >> 4) * 8) * 2);
  const uint4* wl = p.w + warp * 32 + lane;  // la paire de tuiles n8 du warp
  Half yh[Rows];
#pragma unroll
  for (int pass = 0; pass < Rows; ++pass) {
    // La tuile de la passe d'avant n'est plus lue : sa dernière lecture précède la barrière d'avant les
    // points.
    load_nhwc<kC, 1, kIR, kIC, false, RingRows>(s, p, 0, ty0 + pass * kPassRows - 1, tx0 - 1);
    cp_async_wait_all();
    if (p.in_slope != 1.F) {
      __syncthreads();
      prelu_tile<kC, kIR * kIC>(s, p.in_slope);
    }
    pass_sums(yh[pass], tile, v, abase, wl);
  }
  __syncthreads();  // V n'est plus lue : la mémoire partagée reçoit Y
#pragma unroll
  for (int pass = 0; pass < Rows; ++pass) put_pass(yh[pass], s, pass, warp, lane);
  __syncthreads();
  // Y dans la disposition d'accumulate : fragment f, ligne f / 2 du warp, colonnes 16 · (f % 2) à + 15.
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int f = 0; f < Rows * 2; ++f) {
    const int q0 = (warp * Rows + (f >> 1)) * kTW + 16 * (f & 1) + g;
#pragma unroll
    for (int nt = 0; nt < kC / 8; ++nt)
#pragma unroll
      for (int h = 0; h < 2; ++h)
        acc[f][nt].r[h] = *reinterpret_cast<const std::uint32_t*>(s + (q0 + 8 * h) * kLd + nt * 8 + 2 * t);
  }
}

// --- Noyau seul ---

// La couche entière, comme conv_kernel<64, 64, 3, 1, Rows, kNhwc, kNhwc, kF16> sans K découpé : biais,
// arrondi, résiduel et activation à l'écriture.
template <int Rows>
__global__ void __launch_bounds__(kThreads, 2) wino_kernel(Params p) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto* s = reinterpret_cast<__half*>(smem_raw);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int ty0 = static_cast<int>(blockIdx.y) * kWarps * Rows, tx0 = static_cast<int>(blockIdx.x) * kTW;
  Frag<Acc::kF16> acc[Rows * 2][kC / 8];
  wino_sums<Rows>(acc, s, p, ty0, tx0, warp, lane);
  __syncthreads();
  stage<kC, Rows, Acc::kF16>(acc, s, p.bias, warp, lane);
  __syncthreads();
  store<kC, Rows, Out::kNhwc>(s, p, ty0, tx0, 0, 0);
}

}  // namespace kirari::gpu::cuda::rife_native::wino
