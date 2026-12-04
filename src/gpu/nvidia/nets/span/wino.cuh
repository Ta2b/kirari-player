// Sections : Winograd carré ; Winograd vertical.
//
// Les 3×3 carrées des blocs du SPAN natif par Winograd F(2×2, 3×3) (Lavin et Gray ; docs/moteurs.md,
// « Winograd ») : Y = Aᵀ [U ⊙ V] A, U = G g Gᵀ (les poids, rangés une fois à l'envoi, pack_wino), V = Bᵀ d B
// (chaque tuile 4×4 d'entrée). Seize produits par sortie 2×2 au lieu de trente-six : 2,25 fois moins de
// mma. À 64 canaux, sommes f16 seulement : le cran Qualité (f32) garde la convolution directe.
//
// Un bloc garde la tuile kTH × kTW de conv_kernel (mêmes bandes, même masque, même épilogue : finish).
// Il charge une moitié de la tuile à la fois pour loger quatre points de V en mémoire partagée en plus du
// halo. Pour chaque ligne p de V = Bᵀ d B, les quatre colonnes q partagent les lectures des deux lignes
// de d. Les additions gardent le même ordre (f32 puis un arrondi en f16). Le warp w multiplie ces quatre
// V_ξ par U_ξ pour les sorties 16w à 16w + 15, puis accumule chaque contribution en f32 selon Aᵀ.
// Au bout, Y passe en f16 et revient dans la disposition des accumulateurs de conv_kernel.

#pragma once

#include <array>
#include <cuda_fp16.h>

#include "gpu/nvidia/nets/span/native.cuh"

// --- Winograd carré ---

namespace kirari::gpu::cuda::span_native {

inline constexpr int kWinoC = 64;
inline constexpr int kWinoTaps = 4;  // côté de d et de V
inline constexpr int kWinoPoints = kWinoTaps * kWinoTaps;
inline constexpr int kWinoCols = kTW / 2;  // tuiles 2×2 par ligne
inline constexpr int kWinoRows = kTH / 2;  // lignes de sortie par moitié
inline constexpr int kWinoHalf = kWinoRows / 2 * kWinoCols;
inline constexpr int kWinoPoint = kWinoHalf * (kWinoC + 8);  // un V_ξ, en demi-flottants
inline constexpr int kWinoTile = (kWinoRows + 2) * (kTW + 2) * kWinoC * 2;

// La moitié de la tuile et une ligne de V, ou la sortie entière et la 1×1 de la porte.
constexpr int wino_smem_bytes() {
  const int in = kWinoTile + kWinoTaps * kWinoPoint * 2;
  const int out = kTH * kTW * (kWinoC + 8) * 2 + kWinoC * kWinoC * 2;
  return in > out ? in : out;
}
static_assert(wino_smem_bytes() <= 48 * 1024, "deux blocs par SM sans réglage de la mémoire partagée");

// La première ligne de la grille de wino_kernel pour une bande qui commence à y0.
__host__ __device__ constexpr int wino_first_row(int y0) {
  return y0 & ~1;
}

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

using WinoRow = std::array<std::array<std::uint32_t, 4>, kWinoTaps>;

__device__ __forceinline__ WinoRow wino_row(std::uint32_t tile, int offset, int c) {
  using T = Tile<kWinoC, true>;
  WinoRow row;
#pragma unroll
  for (int x = 0; x < kWinoTaps; ++x) {
    const uint4 d = lds128(tile + static_cast<std::uint32_t>(T::at(offset + x, c)));
    row[x] = {d.x, d.y, d.z, d.w};
  }
  return row;
}

// Les deux lignes de d sont lues une seule fois pour les quatre colonnes de V. Huit fils consécutifs
// prennent huit morceaux d'un pixel et les rangent par tuile (pas C + 8) pour ldmatrix.
__device__ __forceinline__ void wino_input(std::uint32_t tile, __half* v, int p) {
  constexpr int kSW = kTW + 2, kChunks = kWinoC / 8, kLdv = kWinoC + 8;
  const int r0 = bt_first(p), r1 = bt_second(p);
  const float sr = bt_sign(p);
#pragma unroll 1
  for (int k = 0; k < kWinoHalf * kChunks / kThreads; ++k) {
    const int item = static_cast<int>(threadIdx.x) + k * kThreads;
    const int tl = item / kChunks, c = item - tl * kChunks;
    const int y = 2 * (tl / kWinoCols), x = 2 * (tl % kWinoCols);
    const WinoRow top = wino_row(tile, (y + r0) * kSW + x, c);
    const WinoRow bottom = wino_row(tile, (y + r1) * kSW + x, c);
#pragma unroll
    for (int q = 0; q < kWinoTaps; ++q) {
      const int c0 = bt_first(q), c1 = bt_second(q);
      const float sc = bt_sign(q);
      std::uint32_t out[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 e00 = unpack_half2(top[c0][j]), e01 = unpack_half2(top[c1][j]);
        const float2 e10 = unpack_half2(bottom[c0][j]), e11 = unpack_half2(bottom[c1][j]);
        out[j] = pack_half2((e00.x + sc * e01.x) + sr * (e10.x + sc * e11.x),
                            (e00.y + sc * e01.y) + sr * (e10.y + sc * e11.y));
      }
      *reinterpret_cast<uint4*>(v + q * kWinoPoint + tl * kLdv + c * 8) =
          make_uint4(out[0], out[1], out[2], out[3]);
    }
  }
}

// Y d'une moitié : ya[ligne de fragments][sortie i·2 + j][tuile n8][4 valeurs], disposition d'un
// Frag<kF32> (tuiles g et g + 8, sorties 2t et 2t + 1) ; YHalf, le même en f16, deux valeurs par mot.
using YAcc = float[2][4][2][4];
using YHalf = std::uint32_t[2][4][2][2];

// M_ξ (la moitié, le point) vers les quatre sorties selon Aᵀ ; une somme débordée est bornée (0 · inf ferait
// un NaN). Le warp prend ses 16 sorties : B de U_ξ en __ldg (wl), A de V_ξ par ldmatrix (abase).
__device__ __forceinline__ void wino_point(YAcc& ya, std::uint32_t abase, const uint4* wl, int point) {
  constexpr int kKC = kWinoC / 16, kNP = kWinoC / 16, kLdv = kWinoC + 8;
  Frag<Acc::kF16> mm[2][2];
#pragma unroll
  for (int m = 0; m < 2; ++m) mm[m][0].clear(), mm[m][1].clear();
#pragma unroll
  for (int ks = 0; ks < kKC; ++ks) {
    const uint4 b = __ldg(wl + (point * kKC + ks) * kNP * 32);
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      std::uint32_t a[4];
      ldmatrix4(a, abase + static_cast<std::uint32_t>((m * 16 * kLdv + ks * 16) * 2));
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

// Y d'une moitié, une seule préparation et deux barrières par ligne de V.
__device__ __forceinline__ void wino_half(YAcc& ya, std::uint32_t tile, __half* v, std::uint32_t abase,
                                          const uint4* wl) {
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int ij = 0; ij < 4; ++ij)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int r = 0; r < 4; ++r) ya[m][ij][nt][r] = 0.F;
#pragma unroll 1
  for (int p = 0; p < kWinoTaps; ++p) {
    __syncthreads();  // la tuile est là (premier tour) ; la ligne précédente de V n'est plus lue
    wino_input(tile, v, p);
    __syncthreads();
#pragma unroll 1
    for (int q = 0; q < kWinoTaps; ++q)
      wino_point(ya, abase + static_cast<std::uint32_t>(q * kWinoPoint * 2), wl, p * kWinoTaps + q);
  }
}

__device__ __forceinline__ void wino_pack(const YAcc& ya, YHalf& yh) {
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int ij = 0; ij < 4; ++ij)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const __half2 y = to_half2(ya[m][ij][nt][2 * h], ya[m][ij][nt][2 * h + 1]);
          yh[m][ij][nt][h] = *reinterpret_cast<const std::uint32_t*>(&y);
        }
}

// Y d'une moitié vers o, au pas C + 8, aux pixels de la tuile de bloc.
__device__ __forceinline__ void wino_store(const YHalf& yh, __half* o, int half, int warp, int lane) {
  constexpr int kLdo = kWinoC + 8;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int ij = 0; ij < 4; ++ij)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int ty = 2 * half + m, tx = g + 8 * h;
          const int pixel = (2 * ty + (ij >> 1)) * kTW + 2 * tx + (ij & 1);
          const int ch = warp * 16 + nt * 8 + 2 * t;
          *reinterpret_cast<std::uint32_t*>(o + pixel * kLdo + ch) = yh[m][ij][nt][h];
        }
}

// Sans porte, applique le biais et le ReLU dans la disposition du Winograd.
template <bool Relu>
__device__ __forceinline__ void wino_plain(const YAcc& ya, __half* o, const float* bias, int warp, int lane) {
  constexpr int kLdo = kWinoC + 8;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int ch = warp * 16 + nt * 8 + 2 * t;
    const float2 b = __ldg(reinterpret_cast<const float2*>(bias + ch));
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int ij = 0; ij < 4; ++ij)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int pixel = (2 * m + (ij >> 1)) * kTW + 2 * (g + 8 * h) + (ij & 1);
          const float2 y = __half22float2(to_half2(ya[m][ij][nt][2 * h], ya[m][ij][nt][2 * h + 1]));
          float a = y.x + b.x, z = y.y + b.y;
          if constexpr (Relu) {
            a = fmaxf(a, 0.F);
            z = fmaxf(z, 0.F);
          }
          *reinterpret_cast<__half2*>(o + pixel * kLdo + ch) = to_half2(a, z);
        }
  }
}

// Y (o, au pas C + 8) dans la disposition des accumulateurs de conv_kernel (accumulate), pour finish.
__device__ __forceinline__ void wino_gather(Frag<Acc::kF16> (&acc)[kMF][kWinoC / 8], const __half* o,
                                            int warp, int lane) {
  constexpr int kLdo = kWinoC + 8;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int f = 0; f < kMF; ++f) {
    const int q0 = (warp * kRows + (f >> 1)) * kTW + 16 * (f & 1) + g;
#pragma unroll
    for (int nt = 0; nt < kWinoC / 8; ++nt)
#pragma unroll
      for (int h = 0; h < 2; ++h)
        acc[f][nt].r[h] = *reinterpret_cast<const std::uint32_t*>(o + (q0 + 8 * h) * kLdo + nt * 8 + 2 * t);
  }
}

// Une 3×3 carrée à 64 canaux par Winograd, sommes f16 ; p.w : les poids de pack_wino. Mêmes paramètres,
// même grille et même sortie que conv_kernel<64, 64, 9, 1, kNhwc, M, Relu, kF16>.
template <Mode M, bool Relu>
__global__ void __launch_bounds__(kThreads) wino_kernel(Params p) {
  static_assert(M != Mode::kPixel, "to_pixel n'est pas carrée");
  constexpr int C = kWinoC, kNP = C / 16, kLdv = C + 8;
  static_assert(kNP == kWarps, "un warp par tranche de 16 sorties");
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto* s = reinterpret_cast<__half*>(smem_raw);
  auto* v = reinterpret_cast<__half*>(smem_raw + kWinoTile);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  // Les tuiles 2×2 partent des lignes paires de l'image, quelle que soit la bande : la sortie ne dépend pas
  // des bandes, au bit près. Une bande qui commence à une ligne impaire calcule la ligne d'avant sans
  // l'écrire (store_nhwc).
  const int ty0 = wino_first_row(p.y0) + static_cast<int>(blockIdx.y) * kTH;
  const int tx0 = static_cast<int>(blockIdx.x) * kTW;
  if (p.mask != nullptr) {  // tout le bloc sort ensemble, avant la première barrière
    const unsigned tile = blockIdx.y * gridDim.x + blockIdx.x;
    if (((__ldg(p.mask + (tile >> 5U)) >> (tile & 31U)) & 1U) == 0U) return;
  }
  const std::uint32_t tile = smem_u32(s);
  // ldmatrix.x4 sur V : la lane l donne la tuile l % 16 du fragment, demi-K l / 16.
  const std::uint32_t abase =
      smem_u32(v) + static_cast<std::uint32_t>(((lane & 15) * kLdv + (lane >> 4) * 8) * 2);
  const uint4* wl = p.w + warp * 32 + lane;  // la paire de tuiles n8 du warp
  YAcc ya;
  YHalf first, second;  // les deux moitiés en f16
#pragma unroll 1
  for (int half = 0; half < 2; ++half) {  // une boucle : le corps n'est pas copié deux fois
    load_nhwc<C, 1, true, kWinoRows>(s, p.in[0], p.in_ld != 0 ? p.in_ld : C, p.fh, p.fw,
                                     ty0 + half * kWinoRows, tx0);
    cp_async_wait_all();
    wino_half(ya, tile, v, abase, wl);
    if constexpr (M == Mode::kPlain) {
      __syncthreads();
      wino_plain<Relu>(ya, s, p.bias, warp, lane);
      __syncthreads();
      store_nhwc<C, kWinoRows>(s, p, ty0 + half * kWinoRows, tx0);
      __syncthreads();
    } else if (half == 0) {
      wino_pack(ya, first);
    }
  }
  if constexpr (M == Mode::kGate) {
    wino_pack(ya, second);
    __syncthreads();  // la tuile et V ne sont plus lus : la mémoire partagée reçoit Y
    wino_store(first, s, 0, warp, lane);
    wino_store(second, s, 1, warp, lane);
    __syncthreads();
    Frag<Acc::kF16> acc[kMF][C / 8];
    wino_gather(acc, s, warp, lane);
    __syncthreads();  // Y est lu : la porte peut charger x à sa place
    finish<C, M, Relu, Acc::kF16>(acc, s, p, ty0, tx0, warp, lane);
  }
}

// Les poids d'une 3×3 carrée ([sortie][position][entrée] en FP16) pour wino_kernel : U_ξ = G g Gᵀ, calculé
// en double et arrondi en f16 (comme winograd_db.py), rangé par pack avec les 16 points à la place des 9
// positions (G = [1 0 0 ; ½ ½ ½ ; ½ −½ ½ ; 0 0 1]).
inline std::vector<std::uint32_t> pack_wino(const std::uint16_t* w, int cout, int cin) {
  static constexpr double kG[4][3] = {{1.0, 0.0, 0.0}, {0.5, 0.5, 0.5}, {0.5, -0.5, 0.5}, {0.0, 0.0, 1.0}};
  std::vector<std::uint16_t> u(static_cast<std::size_t>(cout) * kWinoPoints * cin);
  for (int o = 0; o < cout; ++o)
    for (int c = 0; c < cin; ++c) {
      double g[3][3];
      for (int tap = 0; tap < 9; ++tap) {
        __half_raw raw;
        raw.x = w[(static_cast<std::size_t>(o) * 9 + tap) * cin + c];
        g[tap / 3][tap % 3] = static_cast<double>(__half2float(__half(raw)));
      }
      for (int pp = 0; pp < 4; ++pp)
        for (int qq = 0; qq < 4; ++qq) {
          double sum = 0.0;
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) sum += kG[pp][a] * kG[qq][b] * g[a][b];
          const __half_raw out = __float2half_rn(static_cast<float>(sum));
          u[(static_cast<std::size_t>(o) * kWinoPoints + pp * 4 + qq) * cin + c] = out.x;
        }
    }
  return pack(u.data(), cout, kWinoPoints, cin);
}

}  // namespace kirari::gpu::cuda::span_native

// --- Winograd vertical ---

// Winograd F(2,3) sur les lignes des 3×3 du SPAN FP16 C48 et C64. Chaque paire requiert quatre produits de
// matrices par prise horizontale, au lieu de six. Les deux couches ReLU conservent leurs biais et c3
// applique la 1×1, le résidu et tanh dans la même tuile. L'ordre des sommes diffère du chemin direct.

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
    (Channels == 48 ? (kHeight / 2) * kPoints : kHeight + 2) * kRawWidth * kStride<Channels> * sizeof(__half);

__device__ __forceinline__ std::uint32_t transform_word(std::uint32_t a, std::uint32_t b, bool add) {
  __half2 ah, bh;
  *reinterpret_cast<std::uint32_t*>(&ah) = a;
  *reinterpret_cast<std::uint32_t*>(&bh) = b;
  const __half2 result = add ? __hadd2(ah, bh) : __hsub2(ah, bh);
  return *reinterpret_cast<const std::uint32_t*>(&result);
}

__device__ __forceinline__ float fixed(float x) {
  return isfinite(x) ? x : isnan(x) ? 0.F : fmaxf(-65504.F, fminf(65504.F, x));
}

template <bool Packed>
__device__ __forceinline__ float2 fixed_pair(const Frag<Acc::kF16>& fragment, int h) {
  if constexpr (Packed) {
    const auto& v = reinterpret_cast<const __half2&>(fragment.r[h]);
    // Les NaN donnent +0, les infinis sont bornés et les zéros signés sont conservés.
    const unsigned ordered = __heq2_mask(v, v);
    const auto clipped = __hmin2(__hmax2(v, __float2half2_rn(-65504.F)), __float2half2_rn(65504.F));
    return unpack_half2(reinterpret_cast<const unsigned&>(clipped) & ordered);
  } else {
    const auto v = fragment.pair(h);
    return make_float2(fixed(v.x), fixed(v.y));
  }
}

template <int C, bool Packed>
__device__ __forceinline__ void vertical_gate(__half* s, Params p, int x0, int y0, int warp, int lane) {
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
    float2 cached[kChunks][2];
#pragma unroll
    for (int kc = 0; kc < kKC; ++kc)
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int ch = kc * 16 + j * 8 + 2 * t;
        const float2 bias = __ldg(reinterpret_cast<const float2*>(p.bias + ch));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const auto v =
              __half22float2(*reinterpret_cast<const __half2*>(s + (q0 + 8 * h) * kStride<C> + ch));
          const float2 vb = make_float2(v.x + bias.x, v.y + bias.y);
          cached[2 * kc + j][h] = vb;
          a[kc][2 * j + h] = pack_half2(vb.x, vb.y);
        }
      }
    __syncwarp();
#pragma unroll
    for (int np = 0; np < kKC; ++np) {
      Frag<em> d[2];
      d[0].clear();
      d[1].clear();
#pragma unroll
      for (int kc = 0; kc < kKC; ++kc) {
        const uint4 b = lds128(weight_s + static_cast<unsigned>(((kc * kKC + np) * 32 + lane) * 16));
        d[0].mma(a[kc], b.x, b.y);
        d[1].mma(a[kc], b.z, b.w);
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int channel = np * 16 + j * 8 + 2 * t;
        const float2 b1 = __ldg(reinterpret_cast<const float2*>(p.b1 + channel));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int old_x = x0 + column + g + 8 * h;
          const float2 x = (old_x < p.fw && old_y < p.fh)
                               ? __half22float2(*reinterpret_cast<const __half2*>(
                                     p.skip + (static_cast<long>(old_y) * p.fw + old_x) * C + channel))
                               : make_float2(0.F, 0.F);
          const auto sums = fixed_pair<Packed>(d[j], h), v = cached[2 * np + j][h];
          *reinterpret_cast<__half2*>(s + (q0 + 8 * h) * kStride<C> + channel) =
              to_half2((v.x + x.x) * tanh_approx(sums.x + b1.x), (v.y + x.y) * tanh_approx(sums.y + b1.y));
        }
      }
    }
  }
}

template <int C, bool L1Input>
__device__ __forceinline__ void load_halo(std::uint32_t shared, const Params& p, int x0, int y0, int tid) {
  for (int i = tid; i < (kHeight + 2) * kRawWidth * (C / 8); i += kWorkers<C>) {
    const int pixel = i / (C / 8), c = (i % (C / 8)) * 8;
    const int x = x0 + pixel % kRawWidth - 1, y = y0 + pixel / kRawWidth - 1;
    const bool valid = x >= 0 && x < p.fw && y >= 0 && y < p.fh;
    const auto* from = valid ? p.in[0] + (static_cast<long>(y) * p.fw + x) * C + c : p.in[0];
    const auto dst = shared + static_cast<std::uint32_t>((pixel * kStride<C> + c) * 2);
    if constexpr (L1Input) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
      asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(from),
                   "r"(valid ? 16 : 0));
#else
      cp_async16(dst, from, valid);  // sm_75 : pas de cp.async, la copie synchrone de native.cuh
#endif
    } else {
      cp_async16(dst, from, valid);
    }
  }
  cp_async_wait_all();
}

__device__ __forceinline__ uint4 transform_segment(uint4 a, uint4 b, bool add) {
  return make_uint4(transform_word(a.x, b.x, add), transform_word(a.y, b.y, add),
                    transform_word(a.z, b.z, add), transform_word(a.w, b.w, add));
}

// Écrit une fois V pour chaque pixel et paire de lignes, avant de partager V entre
// les trois prises horizontales et tous les warps de canaux de sortie.
template <int C>
__device__ __forceinline__ void prepare_input(__half* shared, const Params& p, int x0, int y0, int tid) {
  constexpr int kChunks = C / 8;
  for (int i = tid; i < kRawWidth * kChunks; i += kWorkers<C>) {
    const int xp = i / kChunks, c = (i % kChunks) * 8;
    const int x = x0 + xp - 1;
    const auto read = [&](int y) -> uint4 {
      if (x < 0 || x >= p.fw || y < 0 || y >= p.fh) return {};
      return __ldg(reinterpret_cast<const uint4*>(p.in[0] + (static_cast<long>(y) * p.fw + x) * C + c));
    };
    const uint4 d0 = read(y0 - 1), d1 = read(y0);
    const uint4 d2 = read(y0 + 1), d3 = read(y0 + 2);
    const uint4 d4 = read(y0 + 3), d5 = read(y0 + 4);
    auto* out = shared + xp * kStride<C> + c;
    constexpr int kPlane = kRawWidth * kStride<C>;
    *reinterpret_cast<uint4*>(out + 0 * kPlane) = transform_segment(d0, d2, false);
    *reinterpret_cast<uint4*>(out + 1 * kPlane) = transform_segment(d1, d2, true);
    *reinterpret_cast<uint4*>(out + 2 * kPlane) = transform_segment(d2, d1, false);
    *reinterpret_cast<uint4*>(out + 3 * kPlane) = transform_segment(d1, d3, false);
    *reinterpret_cast<uint4*>(out + 4 * kPlane) = transform_segment(d2, d4, false);
    *reinterpret_cast<uint4*>(out + 5 * kPlane) = transform_segment(d3, d4, true);
    *reinterpret_cast<uint4*>(out + 6 * kPlane) = transform_segment(d4, d3, false);
    *reinterpret_cast<uint4*>(out + 7 * kPlane) = transform_segment(d3, d5, false);
  }
}

template <int C>
__device__ __forceinline__ void store_output(const __half* s, const Params& p, int x0, int y0, int tid) {
  const int end = row_end(p);
  for (int i = tid; i < kHeight * kWidth * (C / 8); i += kWorkers<C>) {
    const int px = i / (C / 8), c = (i % (C / 8)) * 8;
    const int x = x0 + px % kWidth, y = y0 + px / kWidth;
    if (x < p.fw && y >= p.y0 && y < end)
      *reinterpret_cast<uint4*>(p.out + (static_cast<long>(y) * p.fw + x) * C + c) =
          *reinterpret_cast<const uint4*>(s + px * kStride<C> + c);
  }
}

// Transformée inverse des sommes et préparation des poids de la porte dans le halo libéré.
template <int C, bool Gate, bool Packed, int ChannelTiles>
__device__ __forceinline__ void store_transform(__half* s, const Params& p,
                                                const Frag<Acc::kF16> (&acc)[2][kPoints][ChannelTiles],
                                                int tid, int lane, int local_y, int channel) {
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
    const float2 bias = __ldg(reinterpret_cast<const float2*>(p.bias + c));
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
            *reinterpret_cast<__half2*>(s + index) = narrowed;
          else {
            const auto v = __half22float2(narrowed);
            *reinterpret_cast<__half2*>(s + index) =
                to_half2(fmaxf(0.F, v.x + bias.x), fmaxf(0.F, v.y + bias.y));
          }
        };
        put(at, a.x + b.x + d.x, a.y + b.y + d.y);
        put(at + kWidth * kStride<C>, b.x - d.x - e.x, b.y - d.y - e.y);
      }
  }
}

// Deux mots en demi-précision par lane, séparés de huit canaux, deviennent
// un uint2 contigu. L'échange conserve les mots et les arrondis de store_transform.
__device__ __forceinline__ void store_relu48(const Params& p, const Frag<Acc::kF16> (&acc)[2][kPoints][2],
                                             int x0, int y0, int lane, int local_y, int out_channel) {
  constexpr int C = 48;
  const int pixel = lane >> 2, pair = lane & 3;
  const int end = row_end(p);
  const int y = y0 + local_y;
  float2 bias[2];
#pragma unroll
  for (int n = 0; n < 2; ++n)
    bias[n] = __ldg(reinterpret_cast<const float2*>(p.bias + out_channel + n * 8 + pair * 2));
#pragma unroll
  for (int f = 0; f < 2; ++f) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int x = x0 + 16 * f + pixel + 8 * h;
      std::uint32_t rows[2][2];
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        const auto a = fixed_pair<true>(acc[f][0][n], h), b = fixed_pair<true>(acc[f][1][n], h);
        const auto d = fixed_pair<true>(acc[f][2][n], h), e = fixed_pair<true>(acc[f][3][n], h);
        const auto relu = [&](const __half2 narrowed) {
          const auto v = __half22float2(narrowed);
          const __half2_raw value = to_half2(fmaxf(0.F, v.x + bias[n].x), fmaxf(0.F, v.y + bias[n].y));
          return std::uint32_t{value.x} | (std::uint32_t{value.y} << 16U);
        };
        rows[0][n] = relu(to_half2(a.x + b.x + d.x, a.y + b.y + d.y));
        rows[1][n] = relu(to_half2(b.x - d.x - e.x, b.y - d.y - e.y));
      }
#pragma unroll
      for (int dy = 0; dy < 2; ++dy) {
        const auto lo = rows[dy][0], hi = rows[dy][1];
        const long offset = (static_cast<long>(y + dy) * p.fw + x) * C + out_channel;
        const bool valid = x < p.fw && y + dy >= p.y0 && y + dy < end;
        // Chaque groupe de quatre lanes traite un pixel et 16 canaux.
        // Lane 0 → 0–3, lane 1 → 8–11, lane 2 → 4–7, lane 3 → 12–15.
        const bool odd = (pair & 1) != 0;
        const auto neighbor = __shfl_xor_sync(0xffffffffU, odd ? lo : hi, 1, 4);
        const uint2 values = odd ? make_uint2(neighbor, hi) : make_uint2(lo, neighbor);
        const int slot = (pair >> 1) | ((pair & 1) << 1);
        if (valid) *reinterpret_cast<uint2*>(p.out + offset + 4 * slot) = values;
      }
    }
  }
}

template <int C, bool Gate, bool Packed, bool Cat, bool DirectRelu, int ChannelTiles>
__device__ __forceinline__ void finish_tile(__half* s, const Params& p, const Params& cat, int x0, int y0,
                                            int tid, int warp, int lane,
                                            const Frag<Acc::kF16> (&acc)[2][kPoints][ChannelTiles],
                                            int local_y, int channel) {
  if constexpr (DirectRelu) {
    static_assert(C == 48 && !Gate && !Cat);
    store_relu48(p, acc, x0, y0, lane, local_y, channel);
    return;
  }
  __syncthreads();
  store_transform<C, Gate, Packed>(s, p, acc, tid, lane, local_y, channel);
  __syncthreads();
  if constexpr (Gate) {
    vertical_gate<C, Packed>(s, p, x0, y0, warp, lane);
    __syncthreads();
  }
  if constexpr (Cat) {
    if constexpr (C == 48) {
      // Il y a six warps pour les canaux de la convolution, et quatre lignes pour la concaténation.
      if (warp < kHeight) fused_cat<C>(s, cat, x0, y0, warp, lane);
    } else {
      fused_cat<C>(s, cat, x0, y0, warp, lane);
    }
    __syncthreads();
    store_output<C>(s, cat, x0, y0, tid);
  } else {
    store_output<C>(s, p, x0, y0, tid);
  }
}

// Une transformée F(2,3) par paire de lignes. L'axe horizontal garde les trois prises directes.
// Deux warps en C64 et trois en C48 partagent les canaux de sortie d'une paire. V reste dans les registres
// à 64 canaux. À 48 canaux, le calcul partagé de V évite de le refaire à chaque prise horizontale.
// Le masque reste celui des tuiles 32 × 8 de SPAN, deux rangées de blocs ici.
template <int C, bool Gate, bool Flat, bool Cat, bool L1Input = false, bool DirectRelu = false>
__device__ __forceinline__ void convolution_tile(Params p, Params cat) {
  static_assert(C == 48 || C == 64);
  constexpr bool Prepared = C == 48;
  constexpr bool Packed = C == 48 || Flat;
  static_assert((kWidth * kHeight * kStride<C> + C * C) * sizeof(__half) <= kShared<C>);
  extern __shared__ __align__(16) unsigned char raw[];
  auto* s = reinterpret_cast<__half*>(raw);
  const auto shared = smem_u32(s);
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int x0 = static_cast<int>(blockIdx.x) * kWidth;
  // Aligner la tuile pour qu'elle ne franchisse jamais une frontière de masque ni une paire.
  const int y0 = (p.y0 & ~(kHeight - 1)) + static_cast<int>(blockIdx.y) * kHeight;
  if (p.mask != nullptr) {
    const unsigned row = static_cast<unsigned>(y0 / kTH);
    const unsigned tile = row * gridDim.x + blockIdx.x;
    if (((__ldg(p.mask + (tile >> 5U)) >> (tile & 31U)) & 1U) == 0U) return;
  }
  if constexpr (Prepared)
    prepare_input<C>(s, p, x0, y0, tid);
  else
    load_halo<C, L1Input>(shared, p, x0, y0, tid);
  __syncthreads();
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
  const auto accumulate = [&](int dx, int step) {
    std::uint32_t a[2][4][4];
    if constexpr (!Prepared) {
#pragma unroll
      for (int f = 0; f < 2; ++f)
#pragma unroll
        for (int r = 0; r < 4; ++r)
          ldmatrix4(a[f][r], base + static_cast<std::uint32_t>(
                                        ((r * kRawWidth + dx + 16 * f) * kStride<C> + step * 16) * 2));
    }
#pragma unroll
    for (int point = 0; point < kPoints; ++point) {
      constexpr int kStart[4]{0, 1, 2, 1}, kEnd[4]{2, 2, 1, 3};
      std::uint32_t v[2][4];
      if constexpr (Prepared) {
#pragma unroll
        for (int f = 0; f < 2; ++f)
          ldmatrix4(v[f], base + static_cast<std::uint32_t>(
                                     ((point * kRawWidth + dx + 16 * f) * kStride<C> + step * 16) * 2));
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
        const uint4 w = __ldg(weights + tile * 32);
#pragma unroll
        for (int f = 0; f < 2; ++f) {
          acc[f][point][2 * tile].mma(v[f], w.x, w.y);
          acc[f][point][2 * tile + 1].mma(v[f], w.z, w.w);
        }
      }
    }
  };
  if constexpr (Flat) {
#pragma unroll 3
    for (int stage = 0; stage < 3 * kInner; ++stage) accumulate(stage / kInner, stage % kInner);
  } else {
#pragma unroll 1
    for (int dx = 0; dx < 3; ++dx) {
#pragma unroll 1
      for (int step = 0; step < kInner; ++step) accumulate(dx, step);
    }
  }
  finish_tile<C, Gate, Packed, Cat, DirectRelu>(s, p, cat, x0, y0, tid, warp, lane, acc, local_y, channel);
}

template <int C, bool Gate, bool Flat = false, bool L1Input = false, bool DirectRelu = false>
__global__ void __launch_bounds__(kWorkers<C>, 3) convolution(Params p) {
  convolution_tile<C, Gate, Flat, false, L1Input, DirectRelu>(p, {});
}

template <int C>
__global__ void __launch_bounds__(kWorkers<C>, C == 48 ? 2 : 3) gate_cat(Params gate, Params cat) {
  convolution_tile<C, true, C == 64, true>(gate, cat);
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
            sum += g[p][ry] * __half2float(__ushort_as_half(w[(o * 9 + ry * 3 + dx) * C + c]));
          data[((o * 3 + dx) * kPoints + p) * C + c] = __half_as_ushort(__float2half_rn(float(sum)));
        }
  return span_native::pack(data.data(), C, 3 * kPoints, C);
}
}  // namespace kirari::gpu::cuda::span_native::vertical
