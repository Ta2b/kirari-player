#pragma once
// Les 3×3 carrées des blocs du SPAN natif par Winograd F(2×2, 3×3) (Lavin et Gray ; docs/span-native16.md,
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
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <array>

#include "gpu/cuda/backend/span_native_conv.dp.hpp"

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
constexpr int wino_first_row(int y0) {
  return y0 & ~1;
}

// Bᵀ : la ligne p vaut d[first] + sign · d[second] (Bᵀ = [1 0 −1 0 ; 0 1 1 0 ; 0 −1 1 0 ; 0 1 0 −1]).
__dpct_inline__ int bt_first(int p) {
  return p == 2 ? 2 : p == 0 ? 0 : 1;
}
__dpct_inline__ int bt_second(int p) {
  return p == 3 ? 3 : p == 2 ? 1 : 2;
}
__dpct_inline__ float bt_sign(int p) {
  return p == 1 ? 1.F : -1.F;
}
// Aᵀ = [1 1 1 0 ; 0 1 −1 −1] : le poids du point p dans la sortie i.
__dpct_inline__ float at_coef(int i, int p) {
  if (i == 0) return p < 3 ? 1.F : 0.F;
  return p == 0 ? 0.F : p == 1 ? 1.F : -1.F;
}

using WinoRow = std::array<std::array<std::uint32_t, 4>, kWinoTaps>;

__dpct_inline__ WinoRow wino_row(std::uint32_t tile, int offset, int c) {
  using T = Tile<kWinoC, true>;
  WinoRow row;
#pragma unroll
  for (int x = 0; x < kWinoTaps; ++x) {
    const sycl::uint4 d = lds128(tile + static_cast<std::uint32_t>(T::at(offset + x, c)));
    row[x] = {d.x(), d.y(), d.z(), d.w()};
  }
  return row;
}

// Les deux lignes de d sont lues une seule fois pour les quatre colonnes de V. Huit fils consécutifs
// prennent huit morceaux d'un pixel et les rangent par tuile (pas C + 8) pour ldmatrix.
/*
DPCT1110:18: The total declared local variable size in device function wino_input exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void wino_input(std::uint32_t tile, sycl::half* v, int p, const sycl::nd_item<3>& item_ct1) {
  constexpr int kSW = kTW + 2, kChunks = kWinoC / 8, kLdv = kWinoC + 8;
  const int r0 = bt_first(p), r1 = bt_second(p);
  const float sr = bt_sign(p);
#pragma unroll 1
  for (int k = 0; k < kWinoHalf * kChunks / kThreads; ++k) {
    const int item = static_cast<int>(item_ct1.get_local_id(2)) + k * kThreads;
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
        const sycl::float2 e00 = unpack_half2(top[c0][j]), e01 = unpack_half2(top[c1][j]);
        const sycl::float2 e10 = unpack_half2(bottom[c0][j]), e11 = unpack_half2(bottom[c1][j]);
        out[j] = pack_half2((e00.x() + sc * e01.x()) + sr * (e10.x() + sc * e11.x()),
                            (e00.y() + sc * e01.y()) + sr * (e10.y() + sc * e11.y()));
      }
      *reinterpret_cast<sycl::uint4*>(v + q * kWinoPoint + tl * kLdv + c * 8) =
          sycl::uint4(out[0], out[1], out[2], out[3]);
    }
  }
}

// Y d'une moitié : ya[ligne de fragments][sortie i·2 + j][tuile n8][4 valeurs], disposition d'un
// Frag<kF32> (tuiles g et g + 8, sorties 2t et 2t + 1) ; YHalf, le même en f16, deux valeurs par mot.
using YAcc = float[2][4][2][4];
using YHalf = std::uint32_t[2][4][2][2];

// M_ξ (la moitié, le point) vers les quatre sorties selon Aᵀ ; une somme débordée est bornée (0 · inf ferait
// un NaN). Le warp prend ses 16 sorties : B de U_ξ en __ldg (wl), A de V_ξ par ldmatrix (abase).
/*
DPCT1110:19: The total declared local variable size in device function wino_point exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void wino_point(YAcc& ya, std::uint32_t abase, const sycl::uint4* wl, int point,
                                const sycl::nd_item<3>& item_ct1) {
  constexpr int kKC = kWinoC / 16, kNP = kWinoC / 16, kLdv = kWinoC + 8;
  Frag<Acc::kF16> mm[2][2];
#pragma unroll
  for (int m = 0; m < 2; ++m) mm[m][0].clear(), mm[m][1].clear();
#pragma unroll
  for (int ks = 0; ks < kKC; ++ks) {
    /*
    DPCT1098:63: The '*' expression is used instead of the __ldg call. These two expressions do not provide
    the exact same functionality. Check the generated code for potential precision and/or performance issues.
    */
    const sycl::uint4 b = *(wl + (point * kKC + ks) * kNP * 32);
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      std::uint32_t a[4];
      ldmatrix4(a, abase + static_cast<std::uint32_t>((m * 16 * kLdv + ks * 16) * 2), item_ct1);
      mm[m][0].mma(a, b.x(), b.y(), item_ct1);
      mm[m][1].mma(a, b.z(), b.w(), item_ct1);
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
        const sycl::float2 f = mm[m][nt].pair(h);
        const float lo = sycl::fmax(sycl::fmin(f.x(), 65504.F), -65504.F),
                    hi = sycl::fmax(sycl::fmin(f.y(), 65504.F), -65504.F);
#pragma unroll
        for (int ij = 0; ij < 4; ++ij) {
          ya[m][ij][nt][2 * h] += coef[ij] * lo;
          ya[m][ij][nt][2 * h + 1] += coef[ij] * hi;
        }
      }
}

// Y d'une moitié, une seule préparation et deux barrières par ligne de V.
__dpct_inline__ void wino_half(YAcc& ya, std::uint32_t tile, sycl::half* v, std::uint32_t abase,
                               const sycl::uint4* wl, const sycl::nd_item<3>& item_ct1) {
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
    /*
    DPCT1118:20: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:64: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();  // la tuile est là (premier tour) ; la ligne précédente de V n'est plus lue
    wino_input(tile, v, p, item_ct1);
    /*
    DPCT1118:21: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    /*
    DPCT1065:65: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();
#pragma unroll 1
    for (int q = 0; q < kWinoTaps; ++q)
      wino_point(ya, abase + static_cast<std::uint32_t>(q * kWinoPoint * 2), wl, p * kWinoTaps + q, item_ct1);
  }
}

__dpct_inline__ void wino_pack(const YAcc& ya, YHalf& yh) {
#pragma unroll
  for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int ij = 0; ij < 4; ++ij)
#pragma unroll
      for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const sycl::half2 y = to_half2(ya[m][ij][nt][2 * h], ya[m][ij][nt][2 * h + 1]);
          yh[m][ij][nt][h] = *reinterpret_cast<const std::uint32_t*>(&y);
        }
}

// Y d'une moitié vers o, au pas C + 8, aux pixels de la tuile de bloc.
__dpct_inline__ void wino_store(const YHalf& yh, sycl::half* o, int half, int warp, int lane) {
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
__dpct_inline__ void wino_plain(const YAcc& ya, sycl::half* o, const float* bias, int warp, int lane) {
  constexpr int kLdo = kWinoC + 8;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int ch = warp * 16 + nt * 8 + 2 * t;
    /*
    DPCT1098:66: The '*' expression is used instead of the __ldg call. These two expressions do not provide
    the exact same functionality. Check the generated code for potential precision and/or performance issues.
    */
    const sycl::float2 b = *(bias + ch);
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int ij = 0; ij < 4; ++ij)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int pixel = (2 * m + (ij >> 1)) * kTW + 2 * (g + 8 * h) + (ij & 1);
          const sycl::float2 y = to_half2(ya[m][ij][nt][2 * h], ya[m][ij][nt][2 * h + 1])
                                     .template convert<float, sycl::rounding_mode::automatic>();
          float a = y.x() + b.x(), z = y.y() + b.y();
          if constexpr (Relu) {
            a = sycl::fmax(a, 0.F);
            z = sycl::fmax(z, 0.F);
          }
          *reinterpret_cast<sycl::half2*>(o + pixel * kLdo + ch) = to_half2(a, z);
        }
  }
}

// Y (o, au pas C + 8) dans la disposition des accumulateurs de conv_kernel (accumulate), pour finish.
__dpct_inline__ void wino_gather(Frag<Acc::kF16> (&acc)[kMF][kWinoC / 8], const sycl::half* o, int warp,
                                 int lane) {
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
/*
DPCT1110:22: The total declared local variable size in device function wino_kernel exceeds 128 bytes and may
cause high register pressure. Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void wino_kernel(Params p, const sycl::nd_item<3>& item_ct1, uint8_t* dpct_local) {
  static_assert(M != Mode::kPixel, "to_pixel n'est pas carrée");
  constexpr int C = kWinoC, kNP = C / 16, kLdv = C + 8;
  static_assert(kNP == kWarps, "un warp par tranche de 16 sorties");
  auto smem_raw = (unsigned char*)dpct_local;
  auto* s = reinterpret_cast<sycl::half*>(smem_raw);
  auto* v = reinterpret_cast<sycl::half*>(smem_raw + kWinoTile);
  const int warp = static_cast<int>(item_ct1.get_local_id(2)) >> 5,
            lane = static_cast<int>(item_ct1.get_local_id(2)) & 31;
  // Les tuiles 2×2 partent des lignes paires de l'image, quelle que soit la bande : la sortie ne dépend pas
  // des bandes, au bit près. Une bande qui commence à une ligne impaire calcule la ligne d'avant sans
  // l'écrire (store_nhwc).
  const int ty0 = wino_first_row(p.y0) + static_cast<int>(item_ct1.get_group(1)) * kTH;
  const int tx0 = static_cast<int>(item_ct1.get_group(2)) * kTW;
  if (p.mask != nullptr) {  // tout le bloc sort ensemble, avant la première barrière
    const unsigned tile = item_ct1.get_group(1) * item_ct1.get_group_range(2) + item_ct1.get_group(2);
    /*
    DPCT1098:67: The '*' expression is used instead of the __ldg call. These two expressions do not provide
    the exact same functionality. Check the generated code for potential precision and/or performance issues.
    */
    if (((*(p.mask + (tile >> 5U)) >> (tile & 31U)) & 1U) == 0U) return;
  }
  const std::uint32_t tile = smem_u32(s);
  // ldmatrix.x4 sur V : la lane l donne la tuile l % 16 du fragment, demi-K l / 16.
  const std::uint32_t abase =
      smem_u32(v) + static_cast<std::uint32_t>(((lane & 15) * kLdv + (lane >> 4) * 8) * 2);
  const sycl::uint4* wl = p.w + warp * 32 + lane;  // la paire de tuiles n8 du warp
  YAcc ya;
  YHalf first, second;  // les deux moitiés en f16
#pragma unroll 1
  for (int half = 0; half < 2; ++half) {  // une boucle : le corps n'est pas copié deux fois
    load_nhwc<C, 1, true, kWinoRows>(s, p.in[0], p.in_ld != 0 ? p.in_ld : C, p.fh, p.fw,
                                     ty0 + half * kWinoRows, tx0, item_ct1);
    cp_async_wait_all();
    /*
    DPCT1118:23: SYCL group functions and algorithms must be encountered in converged control flow. You may
    need to adjust the code.
    */
    wino_half(ya, tile, v, abase, wl, item_ct1);
    if constexpr (M == Mode::kPlain) {
      /*
      DPCT1118:24: SYCL group functions and algorithms must be encountered in converged control flow. You may
      need to adjust the code.
      */
      /*
      DPCT1065:68: Consider replacing sycl::nd_item::barrier() with
      sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
      access to global memory.
      */
      item_ct1.barrier();
      wino_plain<Relu>(ya, s, p.bias, warp, lane);
      /*
      DPCT1118:25: SYCL group functions and algorithms must be encountered in converged control flow. You may
      need to adjust the code.
      */
      /*
      DPCT1065:69: Consider replacing sycl::nd_item::barrier() with
      sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
      access to global memory.
      */
      item_ct1.barrier();
      store_nhwc<C, kWinoRows>(s, p, ty0 + half * kWinoRows, tx0, item_ct1);
      /*
      DPCT1118:26: SYCL group functions and algorithms must be encountered in converged control flow. You may
      need to adjust the code.
      */
      /*
      DPCT1065:70: Consider replacing sycl::nd_item::barrier() with
      sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
      access to global memory.
      */
      item_ct1.barrier();
    } else if (half == 0) {
      wino_pack(ya, first);
    }
  }
  if constexpr (M == Mode::kGate) {
    wino_pack(ya, second);
    /*
    DPCT1065:71: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();  // la tuile et V ne sont plus lus : la mémoire partagée reçoit Y
    wino_store(first, s, 0, warp, lane);
    wino_store(second, s, 1, warp, lane);
    /*
    DPCT1065:72: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();
    Frag<Acc::kF16> acc[kMF][C / 8];
    wino_gather(acc, s, warp, lane);
    /*
    DPCT1065:73: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better performance if there is no
    access to global memory.
    */
    item_ct1.barrier();  // Y est lu : la porte peut charger x à sa place
    finish<C, M, Relu, Acc::kF16>(acc, s, p, ty0, tx0, warp, lane, item_ct1);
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
        uint16_t raw;
        raw = w[(static_cast<std::size_t>(o) * 9 + tap) * cin + c];
        g[tap / 3][tap % 3] = static_cast<double>(
            sycl::vec<sycl::half, 1>(sycl::half(raw)).convert<float, sycl::rounding_mode::automatic>()[0]);
      }
      for (int pp = 0; pp < 4; ++pp)
        for (int qq = 0; qq < 4; ++qq) {
          double sum = 0.0;
          for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) sum += kG[pp][a] * kG[qq][b] * g[a][b];
          const uint16_t out =
              sycl::vec<float, 1>(static_cast<float>(sum)).convert<sycl::half, sycl::rounding_mode::rte>()[0];
          u[(static_cast<std::size_t>(o) * kWinoPoints + pp * 4 + qq) * cin + c] = out;
        }
    }
  return pack(u.data(), cout, kWinoPoints, cin);
}

}  // namespace kirari::gpu::cuda::span_native
