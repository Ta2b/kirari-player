// Sections : Bords en FP16 ; 3×3 avec ReLU en FP8 ; Corps du réseau.
//
// Les bords du SPAN FP8 (conv_1, conv_cat, to_pixel, tous en FP16) par les noyaux du SPAN FP16 natif
// (archive/docs-avant-tri:docs/span-native16.md, « Le FP8 ») : le dégroupage fondu dans le chargement de
// conv_1, qui écrit en une passe l'entrée E4M3 du premier bloc et la tranche 0 de la concaténation ; conv_cat
// qui lit les quatre tranches ; to_pixel avec DepthToSpace et l'anneau. Les blocs restent les noyaux CUTLASS
// FP8. Pris par nets/span/fp8_body.cuh quand SpanFp8Weights::native_edges (--span-native).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "gpu/nvidia/nets/span/fp8.cuh"
#include "gpu/nvidia/nets/span/native.cuh"
#include "gpu/nvidia/nets/span/net.h"
#include "gpu/span_fp8/acc16_policy.h"
#include "gpu/span_fp8/quantize.h"

// --- Bords en FP16 ---

namespace kirari::gpu::cuda {
namespace {

template <int C>
class NativeEdges {
  using M = span_native::Mode;
  using S = span_native::Src;
  static constexpr int kPixel = span_native::kPixel;
  static constexpr int kImageCh = span_native::kImageCh;

 public:
  void size(int height, int width) {
    fh_ = height / 2;
    fw_ = width / 2;
    grid_ = dim3(static_cast<unsigned>((fw_ + span_native::kTW - 1) / span_native::kTW),
                 static_cast<unsigned>((fh_ + span_native::kTH - 1) / span_native::kTH));
  }

  // Les poids de conv_1 ([C][9][16]), conv_cat ([C][4C]) et to_pixel ([48][9][C]), rangés pour les mma.
  cudaError_t upload(const SpanFp8Weights& weights) {
    const auto put = [](Device& w, Device& b, const SpanFp8ConvView& view, int cout, int taps, int cin) {
      const std::vector<std::uint32_t> packed = span_native::pack(view.weights, cout, taps, cin);
      cudaError_t error = w.upload(packed.data(), packed.size() * sizeof(std::uint32_t));
      return error != cudaSuccess ? error
                                  : b.upload(view.bias, static_cast<std::size_t>(cout) * sizeof(float));
    };
    cudaError_t error = put(first_w_, first_b_, weights.first, C, 9, kImageCh);
    if (error == cudaSuccess) error = put(cat_w_, cat_b_, weights.concat, C, 1, 4 * C);
    if (error == cudaSuccess) error = put(pixel_w_, pixel_b_, weights.pixel, kPixel, 9, C);
    return error;
  }

  // conv_1 depuis l'image NCHW : x0 (E4M3, pas C, échelle inv_s8) et la tranche 0 de la concaténation (pas
  // ld).
  void first(cudaStream_t stream, const void* input, std::uint8_t* x0, float inv_s8, __half* slice0,
             int ld) const {
    span_native::Params p = params(first_w_, first_b_, slice0);
    p.in[0] = static_cast<const __half*>(input);
    p.out_ld = ld;
    p.out8 = x0;
    p.inv_s8 = inv_s8;
    constexpr int kSmem = span_native::smem_bytes(kImageCh, C, 9);
    span_native::conv_kernel<kImageCh, C, 9, 1, S::kImage, M::kPlain, false, span_native::Acc::kF32>
        <<<grid_, span_native::kThreads, kSmem, stream>>>(p);
  }

  // conv_cat : les quatre tranches de la concaténation (pas ld) vers out (C canaux). f16 : sommes en f16,
  // une somme débordée notée dans overflow (le mot du FP8, nul sans acc16), comme cat16_.
  void cat(cudaStream_t stream, const __half* concat, int ld, __half* out, bool f16, int* overflow) const {
    span_native::Params p = params(cat_w_, cat_b_, out);
    for (int s = 0; s < 4; ++s) p.in[s] = concat + s * C;
    p.in_ld = ld;
    p.overflow = overflow;
    constexpr int kSmem = span_native::smem_bytes(C, C, 1);
    if (f16)
      span_native::conv_kernel<C, C, 1, 4, S::kNhwc, M::kPlain, false, span_native::Acc::kF16>
          <<<grid_, span_native::kThreads, kSmem, stream>>>(p);
    else
      span_native::conv_kernel<C, C, 1, 4, S::kNhwc, M::kPlain, false, span_native::Acc::kF32>
          <<<grid_, span_native::kThreads, kSmem, stream>>>(p);
  }

  // to_pixel : sortie NCHW FP16 (ou nulle) et/ou l'emplacement de l'anneau ; f16 et overflow comme cat.
  void pixel(cudaStream_t stream, const __half* in, void* output, const SpanFp8Ring& ring, bool f16,
             int* overflow) const {
    span_native::Params p = params(pixel_w_, pixel_b_, static_cast<__half*>(output));
    p.in[0] = in;
    p.overflow = overflow;
    p.surface = ring.surface;
    p.surf_w = ring.width;
    p.surf_h = ring.height;
    constexpr int kSmem = span_native::smem_bytes(C, kPixel, 9);
    if (f16)
      span_native::conv_kernel<C, kPixel, 9, 1, S::kNhwc, M::kPixel, false, span_native::Acc::kF16>
          <<<grid_, span_native::kThreads, kSmem, stream>>>(p);
    else
      span_native::conv_kernel<C, kPixel, 9, 1, S::kNhwc, M::kPixel, false, span_native::Acc::kF32>
          <<<grid_, span_native::kThreads, kSmem, stream>>>(p);
  }

 private:
  span_native::Params params(const Device& w, const Device& b, __half* out) const {
    span_native::Params p;
    p.out = out;
    p.w = w.as<uint4>();
    p.bias = b.as<float>();
    p.fh = fh_;
    p.fw = fw_;
    return p;
  }

  int fh_ = 0, fw_ = 0;
  dim3 grid_;
  Device first_w_, first_b_, cat_w_, cat_b_, pixel_w_, pixel_b_;
};

}  // namespace
}  // namespace kirari::gpu::cuda

// --- 3×3 avec ReLU en FP8 ---

// Les 3×3 C48 et C64 avec ReLU du SPAN FP8 natif (c1/c2). Le K aplati de la convolution est
// celui du kFewChannels de CUTLASS. L'épilogue partage l'écriture E4M3 et FP16 du lecteur.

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

__device__ __forceinline__ void mma(sn::Frag<sn::Acc::kF16>& frag, const U32 (&a)[4], U32 b0, U32 b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
      : "+r"(frag.r[0]), "+r"(frag.r[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma(sn::Frag<sn::Acc::kF32>& frag, const U32 (&a)[4], U32 b0, U32 b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(frag.r[0]), "+f"(frag.r[1]), "+f"(frag.r[2]), "+f"(frag.r[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void add_stage(sn::Frag<sn::Acc::kF16>& sum,
                                          const sn::Frag<sn::Acc::kF16>& stage) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const __half2 a = *reinterpret_cast<const __half2*>(&sum.r[i]);
    const __half2 b = *reinterpret_cast<const __half2*>(&stage.r[i]);
    const __half2 result = __hadd2(a, b);
    sum.r[i] = *reinterpret_cast<const U32*>(&result);
  }
}

__device__ __forceinline__ void add_stage(sn::Frag<sn::Acc::kF32>& sum,
                                          const sn::Frag<sn::Acc::kF32>& stage) {
#pragma unroll
  for (int i = 0; i < 4; ++i) sum.r[i] = __fadd_rn(sum.r[i], stage.r[i]);
}

struct Params {
  const Byte* input;
  const uint4* packed;
  sk::KP epilogue;
  int height, width;
};

// Les quatre fragments A pour un MMA. La moitié au-delà de K a des poids nuls ; son adresse reste chargée.
template <int C, int MF>
__device__ __forceinline__ void load_a(U32 (&a)[MF][4], U32 tile, int row, int lane, int step) {
  const int half = step * 32 + (lane >> 4) * 16;
  const int k = half < Tile<C>::kK ? half : Tile<C>::kK - C;
  const int tap = k / C, c = k % C;
  const int from = row + (tap / 3) * kSW + tap % 3;
#pragma unroll
  for (int f = 0; f < MF; ++f)
    sn::ldmatrix4(a[f],
                  tile + static_cast<U32>((from + (f >> 1) * kSW + 16 * (f & 1)) * Tile<C>::kStride + c));
}

template <int C, int MF, bool Pair, sn::Acc A>
__device__ __forceinline__ void mma_group(sn::Frag<A> (&sum)[MF][C / 8], U32 tile, const uint4* weights,
                                          int row, int lane, int step) {
  constexpr int kPairs = Tile<C>::kChunks;
  U32 a0[MF][4], a1[MF][4];
  load_a<C, MF>(a0, tile, row, lane, step);
  if constexpr (Pair) load_a<C, MF>(a1, tile, row, lane, step + 1);
#pragma unroll
  for (int np = 0; np < kPairs; ++np) {
    const auto* w = weights + (step * kPairs + np) * 32 + lane;
    const uint4 b0 = __ldg(w);
    uint4 b1{};
    if constexpr (Pair) b1 = __ldg(w + kPairs * 32);
#pragma unroll
    for (int f = 0; f < MF; ++f) {
      sn::Frag<A> left, right;
      left.clear();
      right.clear();
      mma(left, a0[f], b0.x, b0.y);
      mma(right, a0[f], b0.z, b0.w);
      if constexpr (Pair) {
        mma(left, a1[f], b1.x, b1.y);
        mma(right, a1[f], b1.z, b1.w);
      }
      add_stage(sum[f][2 * np], left);
      add_stage(sum[f][2 * np + 1], right);
    }
  }
}

template <int C, sn::Acc A>
__device__ __forceinline__ void store_gate(const Params& p, const sn::Frag<A> (&sum)[C / 8],
                                           const __half* w1s, int y, int x, int lane, bool& overflow) {
  constexpr int kNT = C / 8, kKS = C / 16, kLd = C + 8;
  const int g = lane >> 2, t = lane & 3;
  const long r0 = static_cast<long>(y) * p.width + x, r1 = r0 + 8;
  const bool in0 = y < p.height && x < p.width, in1 = y < p.height && x + 8 < p.width;
  const auto& tp = p.epilogue;
  float v[kNT][4];
#pragma unroll
  for (int n = 0; n < kNT; ++n) {
    const int c = n * 8 + 2 * t;
    const float2 bias = __ldg(reinterpret_cast<const float2*>(tp.bias + c));
    const float2 scale = __ldg(reinterpret_cast<const float2*>(tp.alpha_col + c));
    const float2 a = sn::sums(sum[n], 0, overflow);
    const float2 b = sn::sums(sum[n], 1, overflow);
    v[n][0] = fmaf(a.x, scale.x, bias.x);
    v[n][1] = fmaf(a.y, scale.y, bias.y);
    v[n][2] = fmaf(b.x, scale.x, bias.x);
    v[n][3] = fmaf(b.y, scale.y, bias.y);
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
      const __half* wp = w1s + (n * 8 + g) * kLd + ks * 16 + 2 * t;
      sk::mma_f16(d, operands[ks], *reinterpret_cast<const U32*>(wp), *reinterpret_cast<const U32*>(wp + 8));
    }
    const int c = n * 8 + 2 * t;
    const float2 b = __ldg(reinterpret_cast<const float2*>(tp.b1 + c));
    if (in0) {
      const float2 s = sk::skip_value<false>(sk::load_skip<false>(tp.skip, r0, C, c), tp.skip_scale);
      sk::store_pair<false>(tp, C, r0, c, (v[n][0] + s.x) * sk::tanh_approx(d[0] + b.x),
                            (v[n][1] + s.y) * sk::tanh_approx(d[1] + b.y));
    }
    if (in1) {
      const float2 s = sk::skip_value<false>(sk::load_skip<false>(tp.skip, r1, C, c), tp.skip_scale);
      sk::store_pair<false>(tp, C, r1, c, (v[n][2] + s.x) * sk::tanh_approx(d[2] + b.x),
                            (v[n][3] + s.y) * sk::tanh_approx(d[3] + b.y));
    }
  }
}

template <int C, sn::Acc A, bool Gate = false>
__global__ void __launch_bounds__(sn::kThreads) conv(Params p) {
  static_assert(!Gate || (C == 48 && A == sn::Acc::kF32));
  constexpr int kChunks = Tile<C>::kChunks, kStride = Tile<C>::kStride;
  constexpr int kRows = Gate ? 1 : sn::kRows;
  constexpr int kTileRows = sn::kWarps * kRows, kMF = kRows * 2, kPixels = (kTileRows + 2) * kSW;
  __shared__ __align__(16) Byte tile[kPixels * kStride];
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int y0 = static_cast<int>(blockIdx.y) * kTileRows, x0 = static_cast<int>(blockIdx.x) * sn::kTW;
  const U32 base = sn::smem_u32(tile);
  for (int i = tid; i < kPixels * kChunks; i += sn::kThreads) {
    const int pixel = i / kChunks, chunk = i % kChunks;
    const int y = y0 - 1 + pixel / kSW, x = x0 - 1 + pixel % kSW;
    const bool valid = y >= 0 && y < p.height && x >= 0 && x < p.width;
    const auto* from = valid ? p.input + (static_cast<long>(y) * p.width + x) * C + chunk * 16 : p.input;
    sn::cp_async16(base + static_cast<U32>(pixel * kStride + chunk * 16), from, valid);
  }
  constexpr int kLd = C + 8;
  __shared__ __align__(16) __half w1s[Gate ? C * kLd : 1];
  if constexpr (Gate) sk::load_w1<C, kLd, sn::kThreads>(w1s, p.epilogue.w1);
  sn::cp_async_wait_all();
  __syncthreads();

  sn::Frag<A> sum[kMF][C / 8];
#pragma unroll
  for (int f = 0; f < kMF; ++f)
#pragma unroll
    for (int n = 0; n < C / 8; ++n) sum[f][n].clear();
  const int row = warp * kRows * kSW + (lane & 15);
  // CUTLASS TK64 verse le temporaire au premier MMA de chaque tuile K, et au dernier MMA du calcul.
  // Les groupes sont [0], [1,2], …, [dernier pas], avec addition au type de l'accumulateur.
  mma_group<C, kMF, false>(sum, base, p.packed, row, lane, 0);
#pragma unroll 1
  for (int step = 1; step + 1 < Tile<C>::kSteps; step += 2)
    mma_group<C, kMF, true>(sum, base, p.packed, row, lane, step);
  mma_group<C, kMF, false>(sum, base, p.packed, row, lane, Tile<C>::kSteps - 1);
  bool overflow = false;
  if constexpr (Gate) {
#pragma unroll
    for (int f = 0; f < kMF; ++f)
      store_gate<C>(p, sum[f], w1s, y0 + warp * kRows + (f >> 1), x0 + 16 * (f & 1) + (lane >> 2), lane,
                    overflow);
  } else {
#pragma unroll
    for (int n = 0; n < C / 8; ++n) {
      const int c = n * 8 + 2 * (lane & 3);
      const float2 b = __ldg(reinterpret_cast<const float2*>(p.epilogue.bias + c));
      const float2 s = __ldg(reinterpret_cast<const float2*>(p.epilogue.alpha_col + c));
#pragma unroll
      for (int f = 0; f < kMF; ++f) {
        const int y = y0 + warp * kRows + (f >> 1);
        const int x0f = x0 + 16 * (f & 1) + (lane >> 2);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float2 v = sn::sums(sum[f][n], h, overflow);
          const int x = x0f + 8 * h;
          if (y < p.height && x < p.width)
            sk::store_pair<false>(p.epilogue, C, static_cast<long>(y) * p.width + x, c,
                                  fmaxf(fmaf(v.x, s.x, b.x), 0.F), fmaxf(fmaf(v.y, s.y, b.y), 0.F));
        }
      }
    }
  }
  if constexpr (A == sn::Acc::kF16) sk::note_overflow(p.epilogue, overflow);
}

template <int Channels>
void launch_relu(cudaStream_t stream, const Params& p, bool f16) {
  const dim3 grid(static_cast<unsigned>((p.width + sn::kTW - 1) / sn::kTW),
                  static_cast<unsigned>((p.height + sn::kTH - 1) / sn::kTH));
  if (f16)
    conv<Channels, sn::Acc::kF16><<<grid, sn::kThreads, 0, stream>>>(p);
  else
    conv<Channels, sn::Acc::kF32><<<grid, sn::kThreads, 0, stream>>>(p);
}

// Une ligne par warp pour tenir l'attention 1×1 et les sommes f32 sans débordement de registres.
template <int Channels>
void launch_gate(cudaStream_t stream, const Params& p) {
  const dim3 grid(static_cast<unsigned>((p.width + sn::kTW - 1) / sn::kTW),
                  static_cast<unsigned>((p.height + sn::kWarps - 1) / sn::kWarps));
  conv<Channels, sn::Acc::kF32, true><<<grid, sn::kThreads, 0, stream>>>(p);
}

}  // namespace kirari::gpu::cuda::span_native8

// --- Corps du réseau ---

// Le gabarit du réseau SPAN FP8 (nets/span/net.h) : Ch canaux (64, ou 48 sans rembourrage) et l'algorithme
// des convolutions 3×3 à Ch canaux d'entrée (BlockAlg : kOptimized, K par position du filtre, ou
// kFewChannels, K mis à plat). Le SPAN FP16 n'y passe plus : il a ses noyaux natifs (nets/span/native16.cu).
// Le graphe des noyaux est celui du banc tools/bench/fp8/cutlass/span_net.cu ; voir docs/moteurs.md.
// Les poids que reçoit upload sont déjà à la largeur Ch (nets/span/fp8_64.cu).

namespace kirari::gpu::cuda {
namespace {

namespace sk = span_fp8_kernels;
using Alg = cutlass::conv::IteratorAlgorithm;

// Un produit de deux E4M3 au maximum (448 × 448) dépasse le plus grand f16 (65504) : à accumulateur f16, le
// maximum de chaque canal de poids est rangé à 448 / 16 = 28. E4M3 étant flottant, la précision relative ne
// change pas ; seuls les poids sous 1/1792 du maximum de leur canal passent en dénormaux. La porte du reçu
// juge la variante (keep_acc16) : des sommes qui débordent font échouer sa validation, et le paquet garde le
// f32.
constexpr float kAcc16Headroom = 16.F;
constexpr int kPadded = 16;  // conv_1 lit 16 canaux (12 + 4 nuls)
constexpr int kPixel = 48;

// Poids FP8 d'un bloc, rangés [sortie][ligne][colonne][entrée] : échelle par canal de sortie (étape 10.3,
// gpu/span_fp8/quantize.h) « maximum du canal / 448 » (1 pour un canal nul), arrondi au plus proche, saturé.
// headroom > 1 : l'échelle est multipliée d'autant (maximum du canal rangé à 448 / headroom), pour les blocs
// à accumulateur f16.
inline std::vector<float> quantize_fp8(const std::uint16_t* half_bits, std::size_t count, std::size_t outs,
                                       std::vector<std::uint8_t>& out, float headroom) {
  const std::size_t per = count / outs;
  std::vector<float> values(count);
  for (std::size_t i = 0; i < count; ++i) {
    __half_raw raw;
    raw.x = half_bits[i];
    values[i] = __half2float(__half(raw));
  }
  // Les échelles de la référence hôte testée (quantize.h), pas une copie (A02-09).
  std::vector<float> scales = span_fp8::channel_scales(values, outs);
  for (float& scale : scales) scale *= headroom;
  out.resize(values.size());
  for (std::size_t c = 0; c < outs; ++c) {
    for (std::size_t i = c * per; i < (c + 1) * per; ++i)
      out[i] =
          static_cast<std::uint8_t>(__nv_cvt_float_to_fp8(values[i] / scales[c], __NV_SATFINITE, __NV_E4M3));
  }
  return scales;
}

constexpr std::int64_t kAlign = 256;
constexpr std::int64_t align_up(std::int64_t bytes) {
  return (bytes + kAlign - 1) / kAlign * kAlign;
}

template <int Ch, Alg BlockAlg>
class Body final : public SpanFp8Body {
  using E4 = cutlass::float_e4m3_t;
  using F16 = cutlass::half_t;
  static constexpr int kBlocks = SpanFp8Weights::kBlocks;
  static constexpr int kConcat = 4 * Ch;
  static constexpr int kScaleCount = SpanFp8Weights::kScales;
  static constexpr bool kNativeGate = Ch == 48 && BlockAlg == Alg::kFewChannels;
  static constexpr bool kNativeRelu = Ch == 64 || kNativeGate;

  // Blocs : entrée FP8, Ch canaux. Hors blocs : entrée FP16, accumulateur f32.
  template <class Acc>
  using CB = sk::Cfg<E4, 128, 64, 32, 3, Acc, BlockAlg, Ch>;
  using EB = typename CB<float>::E;  // élément des activations des blocs (un octet)
  using C8 = CB<float>;
  using L8 = sk::Launcher<C8, 0, true>;
  using LT = sk::Launcher<C8, 1, false>;
  using C16A = sk::Cfg<F16, 128, 32, 32, 4, float, Alg::kAnalytic, Ch>;
  using C16 = sk::Cfg<F16, 128, 32, 32, 4, float, Alg::kOptimized, Ch>;
  using C16P = sk::Cfg<F16, 128, 32, 32, 4, float, BlockAlg>;  // to_pixel : Ch canaux, kPixel colonnes
  using LC1 = sk::Launcher<C16A, 0, false>;                    // sa sortie out8 entre au bloc 1
  using LCAT = sk::Launcher<C16, 0, false>;
  using LPIX = sk::Launcher<C16P, 2, false>;  // to_pixel, DepthToSpace fondu (étape 3.4a)
  // Étape 3.5a : les mêmes, accumulateur f16 (mma m16n8k16 .f16.f16.f16.f16), choisis par le paquet.
  using C16H = sk::Cfg<F16, 128, 32, 32, 4, F16, Alg::kOptimized, Ch>;
  using C16PH = sk::Cfg<F16, 128, 32, 32, 4, F16, BlockAlg>;
  using LCATH = sk::Launcher<C16H, 0, false>;
  using LPIXH = sk::Launcher<C16PH, 2, false>;
  // Les blocs FP8 à accumulateur f16 (mma m16n8k32 .f16.e4m3.e4m3.f16) avec le même drapeau : sur les
  // GeForce Ada, l'accumulation f32 des mma FP8 tourne à la moitié du débit de l'accumulation f16 (piste N3
  // de la deuxième passe TensorRT). Les poids y sont rangés kAcc16Headroom fois plus bas.
  using C8H = CB<F16>;
  using L8H = sk::Launcher<C8H, 0, true>;
  using LTH = sk::Launcher<C8H, 1, false>;

 public:
  Body(int height, int width)
      : height_(height), width_(width), h_(height / 2), w_(width / 2), npix_(std::int64_t{h_} * w_) {
    edges_.size(height, width);
  }
  ~Body() override {
    if (overflow_host_ != nullptr) static_cast<void>(cudaFreeHost(overflow_host_));
  }
  Body(const Body&) = delete;
  Body& operator=(const Body&) = delete;

  bool upload(const SpanFp8Weights& weights, SpanFp8Status& status, std::string& error) override;
  std::int64_t workspace_bytes() const override {
    // concaténation FP16 de 4·Ch canaux + quatre tampons d'activation FP8 de Ch canaux ;
    // dégroupage et sortie de conv_cat recouvrent des tampons alors inactifs. to_pixel écrit droit dans la
    // sortie.
    const std::int64_t rows = tiled();
    return 2 * kAlign + align_up(rows * kConcat * 2) + align_up(rows * 4 * Ch);
  }
  void bind(void* base) override;
  bool launch_body(cudaStream_t stream, const void* input, std::string& error) override;
  bool launch_tail(cudaStream_t stream, void* output, const SpanFp8Ring& ring, std::string& error) override;
  // Le mot que les noyaux f16 écrivent, lu et remis à 0 sans synchronisation : un débordement se voit un
  // lancement ou deux après le sien.
  int overflow_frames() const override { return counted_ + (pending() ? 1 : 0); }
  SpanFp8AccChange poll_accumulator() override {
    if (!acc16_ || overflow_host_ == nullptr) return SpanFp8AccChange::None;
    if (pending()) {
      ++counted_;
      *static_cast<volatile int*>(overflow_host_) = 0;
    }
    const span_fp8::Acc16Change change = policy_.poll(counted_);
    if (change == span_fp8::Acc16Change::None) return SpanFp8AccChange::None;
    return change == span_fp8::Acc16Change::ToF32 ? SpanFp8AccChange::ToF32 : SpanFp8AccChange::ToF16;
  }

 private:
  struct BlockWeights {
    std::array<Device, 3> w, b;
    Device att_w, att_b;
    std::array<Device, 3> alpha;  // Ch flottants chacun : échelle de l'activation × échelle du canal
  };

  // Les tampons à un multiple de 384 lignes, que les tuiles M de 128 et de 96 (Cfg::kTM, 48 colonnes)
  // divisent : la dernière tuile reste dans son tampon même si une garde manquait (étape 3.1).
  std::int64_t tiled() const { return (npix_ + 383) / 384 * 384; }
  // L'échelle de l'activation qui entre dans la convolution i du bloc b (s_in, s_r1, s_r2).
  float act_scale(std::size_t b, std::size_t i) const {
    if (i > 0) return scales_[i + 3 * b];
    return b == 0 ? scales_[0] : scales_[1 + 3 * (b - 1) + 2];
  }
  bool upload_block(std::size_t b, const SpanFp8Weights& weights, SpanFp8Status& status, std::string& error);
  // L'échelle par colonne de la convolution i d'un bloc.
  const float* col_scale(const BlockWeights& bw, std::size_t i) const {
    return bw.alpha[i].template as<float>();
  }
  void bind_block(std::size_t b, std::uint8_t* const (&x)[2], std::uint8_t* r1, std::uint8_t* r2,
                  __half* cat_in);
  bool failed(cudaStream_t stream, std::string& error) const;

  int height_, width_, h_, w_;
  std::int64_t npix_;
  Device c1_w_, c1_b_, cat_w_, cat_b_, pix_w_, pix_b_;
  std::array<BlockWeights, kBlocks> blocks_;
  int used_ = kBlocks;  // blocs du modèle (étape 3.2c)
  std::array<float, kScaleCount> scales_{};
  bool acc16_ = false;
  int* overflow_host_ = nullptr;  // mémoire de l'hôte projetée (KP::overflow) ; nulle sans acc16
  int* overflow_dev_ = nullptr;   // sa vue d'appareil
  int counted_ = 0;               // images débordées vues par poll_accumulator
  span_fp8::Acc16Policy policy_;
  bool pending() const {
    return overflow_host_ != nullptr && *static_cast<volatile int*>(overflow_host_) != 0;
  }
  bool f16_now() const { return acc16_ && policy_.f16(); }

  // Lancements : leurs paramètres portent les adresses de la zone de travail (bind).
  LC1 c1_;
  std::array<L8, kBlocks> la_, lb_;
  std::array<LT, kBlocks> lc_;
  // Les deux ReLU et, en C48 f32, l'épilogue d'attention, aux mêmes adresses que CUTLASS.
  std::array<std::array<span_native8::Params, kNativeGate ? 3 : 2>, kNativeRelu ? kBlocks : 0> native_{};
  bool native_relu_ = false;
  bool use_native(std::size_t conv) const {
    // Un paquet f16 doit pouvoir repasser en f32 après débordement sans changer ses poids déjà rangés.
    return native_relu_ && (conv < 2 || (kNativeGate && !acc16_));
  }
  LCAT cat_;
  LPIX pix_;
  LCATH cat16_;
  LPIXH pix16_;
  std::array<L8H, kBlocks> la16_, lb16_;  // blocs à accumulateur f16 (acc16)
  std::array<LTH, kBlocks> lc16_;
  void* workspace_ = nullptr;
  __half* unshuffled_ = nullptr;  // recouvre r1 (posé par bind)
  // Les bords natifs (SpanFp8Weights::native_edges) : conv_1, conv_cat et to_pixel par les noyaux du FP16
  // natif ; les adresses que bind pose pour eux.
  NativeEdges<Ch> edges_;
  bool native_edges_ = false;
  std::uint8_t* x0_ = nullptr;
  __half* cat_in_ = nullptr;
  __half* cat_out_ = nullptr;
  cudaError_t attribute_ = cudaSuccess;
};

template <int Ch, Alg BlockAlg>
bool Body<Ch, BlockAlg>::upload(const SpanFp8Weights& weights, SpanFp8Status& status, std::string& error) {
  used_ = weights.blocks;
  acc16_ = weights.acc16;
  native_edges_ = weights.native_edges;
  native_relu_ = kNativeRelu && weights.native_relu;
  scales_.fill(1.F);
  for (std::size_t i = 0; i < static_cast<std::size_t>(1 + 3 * used_); ++i) scales_[i] = weights.scales[i];

  // false : l'envoi a échoué, status et error le disent.
  const auto sent = [&](cudaError_t result, const char* what) {
    if (result == cudaSuccess) return true;
    static_cast<void>(cudaGetLastError());
    status = result == cudaErrorMemoryAllocation ? SpanFp8Status::OutOfMemory : SpanFp8Status::Failed;
    error = std::string(what) + " : " + cudaGetErrorString(result);
    return false;
  };
  const auto put_half = [&](Device& to, const SpanFp8ConvView& conv, std::size_t count) {
    return sent(to.upload(conv.weights, count * sizeof(std::uint16_t)), "poids");
  };
  const auto put_bias = [&](Device& to, const SpanFp8ConvView& conv, std::size_t count) {
    return sent(to.upload(conv.bias, count * sizeof(float)), "biais");
  };
  if (!put_half(c1_w_, weights.first, std::size_t{Ch} * 9 * kPadded) || !put_bias(c1_b_, weights.first, Ch) ||
      !put_half(cat_w_, weights.concat, std::size_t{Ch} * kConcat) || !put_bias(cat_b_, weights.concat, Ch) ||
      !put_half(pix_w_, weights.pixel, std::size_t{kPixel} * 9 * Ch) ||
      !put_bias(pix_b_, weights.pixel, kPixel))
    return false;
  for (std::size_t b = 0; b < static_cast<std::size_t>(used_); ++b)
    if (!upload_block(b, weights, status, error)) return false;
  if (native_edges_ && !sent(edges_.upload(weights), "poids des bords natifs")) return false;
  if (acc16_ && overflow_host_ == nullptr) {
    void* host = nullptr;
    if (!sent(cudaHostAlloc(&host, sizeof(int), cudaHostAllocMapped), "mot de débordement")) return false;
    overflow_host_ = static_cast<int*>(host);
    *overflow_host_ = 0;
    void* dev = nullptr;
    if (!sent(cudaHostGetDevicePointer(&dev, host, 0), "mot de débordement")) return false;
    overflow_dev_ = static_cast<int*>(dev);
  }
  status = SpanFp8Status::Ok;
  return true;
}

// Les poids du bloc b : FP8 à l'échelle de leur canal, biais, attention.
template <int Ch, Alg BlockAlg>
bool Body<Ch, BlockAlg>::upload_block(std::size_t b, const SpanFp8Weights& weights, SpanFp8Status& status,
                                      std::string& error) {
  const auto sent = [&](cudaError_t result, const char* what) {
    if (result == cudaSuccess) return true;
    static_cast<void>(cudaGetLastError());
    status = result == cudaErrorMemoryAllocation ? SpanFp8Status::OutOfMemory : SpanFp8Status::Failed;
    error = std::string(what) + " : " + cudaGetErrorString(result);
    return false;
  };
  constexpr std::size_t kBlockWeights = std::size_t{Ch} * 9 * Ch;
  BlockWeights& bw = blocks_[b];
  for (std::size_t i = 0; i < 3; ++i) {
    const SpanFp8ConvView& conv = weights.conv[b][i];
    if (!sent(bw.b[i].upload(conv.bias, Ch * sizeof(float)), "biais")) return false;
    std::vector<std::uint8_t> q;
    const std::vector<float> w_scale =
        quantize_fp8(conv.weights, kBlockWeights, Ch, q, acc16_ ? kAcc16Headroom : 1.F);
    std::array<float, Ch> alpha{};
    for (std::size_t c = 0; c < alpha.size(); ++c) alpha[c] = act_scale(b, i) * w_scale[c];
    if (!sent(bw.alpha[i].upload(alpha.data(), sizeof(alpha)), "échelles des poids FP8")) return false;
    if constexpr (kNativeRelu) {
      if (use_native(i)) {
        const auto packed = span_native8::pack<Ch>(q);
        if (!sent(bw.w[i].upload(packed.data(), packed.size() * sizeof(packed[0])), "poids FP8 natifs"))
          return false;
        continue;
      }
    }
    if (!sent(bw.w[i].upload(q.data(), q.size()), "poids FP8")) return false;
  }
  const SpanFp8ConvView& att = weights.attention[b];
  return sent(bw.att_w.upload(att.weights, std::size_t{Ch} * Ch * sizeof(std::uint16_t)), "poids") &&
         sent(bw.att_b.upload(att.bias, Ch * sizeof(float)), "biais");
}

template <int Ch, Alg BlockAlg>
void Body<Ch, BlockAlg>::bind_block(std::size_t b, std::uint8_t* const (&x)[2], std::uint8_t* r1,
                                    std::uint8_t* r2, __half* cat_in) {
  const bool last = b + 1 == static_cast<std::size_t>(used_);
  const std::uint8_t* xin = x[b % 2];
  std::uint8_t* xout = x[(b + 1) % 2];
  BlockWeights& bw = blocks_[b];
  // Les deux accumulateurs sur les mêmes poids : le passage d'un accumulateur à l'autre (poll_accumulator)
  // n'a qu'à changer de lancement.
  const auto init = [&](auto& plain, auto& half, const std::uint8_t* in, std::size_t i, const sk::KP& k) {
    if constexpr (kNativeRelu) {
      if (use_native(i)) {
        sk::KP guarded = k;
        guarded.overflow = overflow_dev_;
        native_[b][i] = {.input = in,
                         .packed = bw.w[i].template as<uint4>(),
                         .epilogue = guarded,
                         .height = h_,
                         .width = w_};
        return;
      }
    }
    const auto* in8 = reinterpret_cast<const EB*>(in);
    plain.init(h_, w_, 3, 1, Ch, Ch, in8, bw.w[i].template as<EB>(), k);
    if (!acc16_) return;
    sk::KP guarded = k;
    guarded.overflow = overflow_dev_;
    half.init(h_, w_, 3, 1, Ch, Ch, in8, bw.w[i].template as<EB>(), guarded);
  };
  {  // c1 + Relu -> FP8 ; pour le dernier bloc, aussi FP16 dans la tranche 3 (son relu1)
    sk::KP k;
    k.alpha_col = col_scale(bw, 0);
    k.bias = bw.b[0].template as<float>();
    k.out8 = r1;
    k.inv_s8 = 1.F / scales_[1 + 3 * b];
    if (last) {
      k.out16 = cat_in + 3 * Ch;
      k.ld16 = kConcat;
    }
    init(la_[b], la16_[b], xin, 0, k);
  }
  {
    sk::KP k;
    k.alpha_col = col_scale(bw, 1);
    k.bias = bw.b[1].template as<float>();
    k.out8 = r2;
    k.inv_s8 = 1.F / scales_[2 + 3 * b];
    init(lb_[b], lb16_[b], r1, 1, k);
  }
  {  // fin de bloc : c3, attention 1x1, tanh, saut, produit
    sk::KP k;
    k.skip = xin;
    k.skip_scale = act_scale(b, 0);
    k.alpha_col = col_scale(bw, 2);
    k.bias = bw.b[2].template as<float>();
    k.w1 = bw.att_w.template as<__half>();
    k.b1 = bw.att_b.template as<float>();
    if (!last) {
      k.out8 = xout;
      k.inv_s8 = 1.F / scales_[3 + 3 * b];
    }
    if (b == 0) {  // sortie du bloc 1 : tranche 2
      k.out16 = cat_in + 2 * Ch;
      k.ld16 = kConcat;
    }
    if (last) {  // sortie du dernier bloc : tranche 1
      k.out16 = cat_in + Ch;
      k.ld16 = kConcat;
    }
    init(lc_[b], lc16_[b], r2, 2, k);
  }
}

template <int Ch, Alg BlockAlg>
void Body<Ch, BlockAlg>::bind(void* base) {
  workspace_ = base;
  auto* bytes = static_cast<std::uint8_t*>(base);
  const std::int64_t rows = tiled();
  __half* cat_in = reinterpret_cast<__half*>(bytes);
  std::uint8_t* region = bytes + align_up(rows * kConcat * 2);
  const std::int64_t act = rows * Ch;  // un tampon d'activation des blocs
  std::uint8_t* const x[2] = {region, region + act};
  std::uint8_t* r1 = region + 2 * act;
  std::uint8_t* r2 = region + 3 * act;
  // Le dégroupage (16 canaux FP16, 32 o) et la sortie de conv_cat (Ch canaux FP16, 2·Ch o) tiennent dans r1
  // et r2 qui se suivent (2·Ch o par ligne).
  unshuffled_ = reinterpret_cast<__half*>(r1);
  auto* cat_out = reinterpret_cast<__half*>(r1);
  x0_ = x[0];
  cat_in_ = cat_in;
  cat_out_ = cat_out;

  {  // conv_1 : sorties FP8 (entrée du bloc 1) et FP16 (tranche 0 de la concaténation)
    sk::KP k;
    k.bias = c1_b_.as<float>();
    k.out8 = x[0];
    k.inv_s8 = 1.F / scales_[0];
    k.out16 = cat_in;
    k.ld16 = kConcat;
    c1_.init(h_, w_, 3, 1, kPadded, Ch, reinterpret_cast<const F16*>(unshuffled_), c1_w_.as<F16>(), k);
  }
  for (std::size_t b = 0; b < static_cast<std::size_t>(used_); ++b) bind_block(b, x, r1, r2, cat_in);
  {
    sk::KP k;
    k.bias = cat_b_.as<float>();
    k.out16 = cat_out;
    k.ld16 = Ch;
    sk::KP p;  // sortie et surface posées à chaque lancement (launch_tail)
    p.bias = pix_b_.as<float>();
    const auto* cat_src = reinterpret_cast<const F16*>(cat_in);
    const auto* pix_src = reinterpret_cast<const F16*>(cat_out);
    cat_.init(h_, w_, 1, 0, kConcat, Ch, cat_src, cat_w_.as<F16>(), k);
    pix_.init(h_, w_, 3, 1, Ch, kPixel, pix_src, pix_w_.as<F16>(), p);
    if (acc16_) {
      k.overflow = overflow_dev_;
      p.overflow = overflow_dev_;
      cat16_.init(h_, w_, 1, 0, kConcat, Ch, cat_src, cat_w_.as<F16>(), k);
      pix16_.init(h_, w_, 3, 1, Ch, kPixel, pix_src, pix_w_.as<F16>(), p);
    }
  }
  attribute_ = c1_.attribute;
  for (std::size_t b = 0; b < static_cast<std::size_t>(used_); ++b)
    for (const cudaError_t e : {la_[b].attribute, lb_[b].attribute, lc_[b].attribute, la16_[b].attribute,
                                lb16_[b].attribute, lc16_[b].attribute})
      if (attribute_ == cudaSuccess) attribute_ = e;
  for (const cudaError_t e : {cat_.attribute, pix_.attribute, cat16_.attribute, pix16_.attribute})
    if (attribute_ == cudaSuccess) attribute_ = e;
}

// Vrai si un lancement de stream a échoué, avec le motif dans error.
template <int Ch, Alg BlockAlg>
bool Body<Ch, BlockAlg>::failed(cudaStream_t /*stream*/, std::string& error) const {
  const cudaError_t result = cudaGetLastError();
  if (result == cudaSuccess) return false;
  error = std::string("lancement des noyaux : ") + cudaGetErrorString(result);
  return true;
}

template <int Ch, Alg BlockAlg>
bool Body<Ch, BlockAlg>::launch_body(cudaStream_t stream, const void* input, std::string& error) {
  if (workspace_ == nullptr) {
    error = "zone de travail absente";
    return false;
  }
  if (attribute_ != cudaSuccess) {
    error = std::string("mémoire partagée des noyaux refusée : ") + cudaGetErrorString(attribute_);
    return false;
  }
  static_cast<void>(cudaGetLastError());  // une erreur d'un appel d'avant n'est pas celle de ces lancements
  if (native_edges_) {  // dégroupage fondu dans conv_1 : E4M3 du bloc 1 et tranche 0 en une passe
    edges_.first(stream, input, x0_, 1.F / scales_[0], cat_in_, kConcat);
  } else {
    const int grid = static_cast<int>((npix_ + 255) / 256);
    unshuffle_kernel<<<grid, 256, 0, stream>>>(static_cast<const __half*>(input), unshuffled_, height_,
                                               width_);
    c1_.launch(stream);
  }
  for (std::size_t b = 0; b < static_cast<std::size_t>(used_); ++b) {
    const bool f16 = f16_now();
    if constexpr (kNativeRelu) {
      if (native_relu_) {
        span_native8::launch_relu<Ch>(stream, native_[b][0], f16);
        span_native8::launch_relu<Ch>(stream, native_[b][1], f16);
        if constexpr (kNativeGate) {
          if (use_native(2)) {
            span_native8::launch_gate<Ch>(stream, native_[b][2]);
            continue;
          }
        }
      }
    }
    if (!native_relu_) {
      if (f16) {
        la16_[b].launch(stream);
        lb16_[b].launch(stream);
      } else {
        la_[b].launch(stream);
        lb_[b].launch(stream);
      }
    }
    if (f16)
      lc16_[b].launch(stream);
    else
      lc_[b].launch(stream);
  }
  if (native_edges_)
    edges_.cat(stream, cat_in_, kConcat, cat_out_, f16_now(), overflow_dev_);
  else if (f16_now())
    cat16_.launch(stream);
  else
    cat_.launch(stream);
  return !failed(stream, error);
}

template <int Ch, Alg BlockAlg>
bool Body<Ch, BlockAlg>::launch_tail(cudaStream_t stream, void* output, const SpanFp8Ring& ring,
                                     std::string& error) {
  if (workspace_ == nullptr) {
    error = "zone de travail absente";
    return false;
  }
  if (output == nullptr && ring.surface.object == 0) {
    error = "ni sortie ni surface";
    return false;
  }
  const auto tail = [&](auto& pix) {
    pix.kp.out16 = static_cast<__half*>(output);
    pix.kp.surface = ring.surface;
    pix.kp.surf_w = ring.width;
    pix.kp.surf_h = ring.height;
    pix.launch(stream);
  };
  if (native_edges_)
    edges_.pixel(stream, cat_out_, output, ring, f16_now(), overflow_dev_);
  else if (f16_now())
    tail(pix16_);
  else
    tail(pix_);
  return !failed(stream, error);
}

}  // namespace
}  // namespace kirari::gpu::cuda
