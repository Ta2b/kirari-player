#pragma once
// Kernels of the CNN backbone of native GMFlow (docs/engines.md), on the kernels/conv/conv.cuh family: same
// tiles (4 warps, Rows rows per warp over 32 columns), same slices of Kc input channels, same fragments and
// packed weights, same mma sums (accumulate) and same bias rounding (stage).
//
// The stride-2 7 × 7 loads the two images of three FP16 planes. The normal path applies Sub then Div with the
// graph's FP16 roundings and a zero halo. With the folded weights, the halo is pad. The image piece is
// unfolded in shared memory into 160 values per output pixel, k = (dy · 7 + dx) · 3 + plane, zeros beyond
// 147: a 1 × 1 of 160 channels for accumulate.
//
// The stride-2 1 × 1 convolutions load one pixel out of two into the tile of a stride-1 1 × 1.
//
// InstanceNorm without parameters: the epilogue adds Σx and Σx² of what it writes (the FP16 values, after the
// bias) per image and per channel, in f32, with one partial sum per block. The next convolution normalizes
// and applies the Relu to the tile it loads (kNorm), in f32 then rounded to FP16, like RIFE's PReLU at read
// time; the border outside the image stays zero.
//
// The end of a residual block happens element by element: relu(shortcut + block), each normalized if needed,
// a single FP16 write.
//
// The tensors of one image follow the other's. On a resume, the grid only covers the right image.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include "gpu/nvidia/kernels/conv/conv.cuh"

namespace kirari::gpu::cuda::gmflow_backbone {

namespace cn = conv_native;
using cn::Acc;
using cn::kThreads;
using cn::kTW;
using cn::kWarps;

// A convolution's read: NHWC as is (by cp.async), or NHWC normalized then Relu (kNorm).
enum class In : int { kPlain, kNorm };

inline constexpr int kMaxChannels = 128;
inline constexpr int kStemK = 160;         // 7 · 7 · 3 = 147 products, by 16
inline constexpr int kStemRows = 1;        // tile of 4 × 32 output pixels
inline constexpr int kStemPatchRows = 13;  // (4 - 1) · 2 + 7 image rows
inline constexpr int kStemPatchCols = 69;  // (32 - 1) · 2 + 7 columns
inline constexpr int kStemLds = kStemK + 8;
inline constexpr int kReduceBytes = kThreads * 4 * 4;  // Σ and Σ² of two channels per thread

struct Params {
  const __half* in = nullptr;  // NHWC with in_ld channels; the 7 × 7: the three planes of each image
  int in_ld = 0;
  int ih = 0, iw = 0;
  const float2* in_stats = nullptr;  // kNorm: [image][in_ld] of (mean, inverse of the standard deviation)
  __half* out = nullptr;             // NHWC with out_ld channels
  int out_ld = 0;
  int oh = 0, ow = 0;
  float* partial_stats = nullptr;  // non-null: [image][spatial tile][Σx, Σx²][out_ld]
  const uint4* w = nullptr;        // packed weights, one pack per output tile
  const float* bias = nullptr;
  int cin = 0;          // multiple of Kc (the 7 × 7: kStemK)
  int tiles = 1;        // tiles of CT output channels
  int first_image = 0;  // 1: only the right side is computed
  bool swap_output_images = false;
  float pad[3] = {0.F, 0.F, 0.F};  // the 7 × 7: means, also used as the halo with the folded weights
  float deviation[3] = {0.F, 0.F, 0.F};
  bool normalize_image = false;
};

// Eight FP16 values normalized then Relu, rounded to FP16.
__device__ __forceinline__ uint4 normalize8(uint4 v, const float (&m)[8], const float (&r)[8]) {
  std::uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    __half2 h;
    *reinterpret_cast<std::uint32_t*>(&h) = w[j];
    const float2 f = __half22float2(h);
    h = __floats2half2_rn(fmaxf((f.x - m[2 * j]) * r[2 * j], 0.F),
                          fmaxf((f.y - m[2 * j + 1]) * r[2 * j + 1], 0.F));
    w[j] = *reinterpret_cast<std::uint32_t*>(&h);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

// The slice [c0, c0 + Kc) of the input tile in shared memory (stride Kc + 8), IR × IC pixels read Step by
// Step from (y0, x0), stored like cn::load_nhwc (even then odd columns at stride 2, GS = 2); zeros outside
// the image. kNorm: normalized and Relu, stats the image's sums.
template <int Kc, int GS, int Step, int IR, int IC, In I>
__device__ __forceinline__ void load_tile(__half* s, const Params& p, const __half* in, const float2* stats,
                                          int c0, int y0, int x0) {
  constexpr int kChunks = Kc / 8, kLds = Kc + 8;
  static_assert(kThreads % kChunks == 0, "each thread keeps its eight channels");
  const int chunk = static_cast<int>(threadIdx.x) % kChunks;
  float m[8] = {}, r[8] = {};
  if constexpr (I == In::kNorm) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const float2 n = __ldg(stats + c0 + chunk * 8 + j);
      m[j] = n.x;
      r[j] = n.y;
    }
  }
  const std::uint32_t base = cn::smem_u32(s);
  for (int i = static_cast<int>(threadIdx.x); i < IR * IC * kChunks; i += kThreads) {
    const int q = i / kChunks;
    const int row = q / IC, col = q - row * IC;
    const int y = y0 + row * Step, x = x0 + col * Step;
    const bool ok = y >= 0 && y < p.ih && x >= 0 && x < p.iw;
    const __half* from = ok ? in + (static_cast<long>(y) * p.iw + x) * p.in_ld + c0 + chunk * 8 : in;
    const int at = (row * IC + cn::smem_col<GS, IC>(col)) * kLds + chunk * 8;
    if constexpr (I == In::kNorm) {
      *reinterpret_cast<uint4*>(s + at) =
          ok ? normalize8(__ldg(reinterpret_cast<const uint4*>(from)), m, r) : make_uint4(0U, 0U, 0U, 0U);
    } else {
      cn::cp_async16(base + static_cast<std::uint32_t>(at * 2), from, ok);
    }
  }
}

// The output tile (shared memory, stride CT + 8) to out, in whole rows.
template <int CT, int Rows, bool Relu>
__device__ __forceinline__ void store_tile(const __half* o, const Params& p, __half* out, int ty0, int tx0,
                                           int n0) {
  constexpr int kTH = kWarps * Rows, kLdo = CT + 8, kChunks = CT / 8;
  for (int i = static_cast<int>(threadIdx.x); i < kTH * kTW * kChunks; i += kThreads) {
    const int q = i / kChunks, c = i - q * kChunks;
    const int y = ty0 + q / kTW, x = tx0 + q % kTW;
    if (y >= p.oh || x >= p.ow) continue;
    uint4 values = *reinterpret_cast<const uint4*>(o + q * kLdo + c * 8);
    if constexpr (Relu) {
      auto* halves = reinterpret_cast<__half2*>(&values);
      const __half2 zero = __floats2half2_rn(0.F, 0.F);
#pragma unroll
      for (int j = 0; j < 4; ++j) halves[j] = __hmax2_nan(halves[j], zero);
    }
    *reinterpret_cast<uint4*>(out + (static_cast<long>(y) * p.ow + x) * p.out_ld + n0 + c * 8) = values;
  }
}

// Σx and Σx² of channels [n0, n0 + CT) of the valid pixels of this tile. Each thread sums two channels for a
// group of pixels. The CTA's result is read back in a fixed order by the next reduction.
template <int CT, int Rows>
__device__ __forceinline__ void store_stats(const __half* o, float4* red, const Params& p, float* sum,
                                            int ty0, int tx0, int n0) {
  constexpr int kTH = kWarps * Rows, kLdo = CT + 8, kPairs = CT / 2, kGroups = kThreads / kPairs;
  const int pair = static_cast<int>(threadIdx.x) % kPairs, group = static_cast<int>(threadIdx.x) / kPairs;
  float4 acc = make_float4(0.F, 0.F, 0.F, 0.F);
  for (int q = group; q < kTH * kTW; q += kGroups) {
    if (ty0 + q / kTW >= p.oh || tx0 + q % kTW >= p.ow) continue;
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(o + q * kLdo + 2 * pair));
    acc.x += v.x;
    acc.y += v.y;
    acc.z += v.x * v.x;
    acc.w += v.y * v.y;
  }
  red[threadIdx.x] = acc;
  __syncthreads();
  if (static_cast<int>(threadIdx.x) < CT) {
    const int n = static_cast<int>(threadIdx.x), odd = n & 1;
    float s = 0.F, s2 = 0.F;
#pragma unroll
    for (int g = 0; g < kGroups; ++g) {
      const float4 v = red[g * kPairs + (n >> 1)];
      s += odd != 0 ? v.y : v.x;
      s2 += odd != 0 ? v.w : v.z;
    }
    sum[n0 + n] = s;
    sum[p.out_ld + n0 + n] = s2;
  }
}

// The end of a convolution: bias and FP16 rounding in shared memory (s), write, then the statistics.
template <int CT, int Rows, Acc A, bool Relu = false>
__device__ __forceinline__ void finish(const cn::Frag<A> (&acc)[Rows * 2][CT / 8], __half* s, const Params& p,
                                       int image, int tile, int ty0, int tx0, int warp, int lane) {
  constexpr int kTH = kWarps * Rows;
  const int n0 = tile * CT;
  cn::stage<CT, Rows, A>(acc, s, p.bias + n0, warp, lane);
  __syncthreads();
  const int out_image = image ^ static_cast<int>(p.swap_output_images);
  store_tile<CT, Rows, Relu>(s, p, p.out + static_cast<long>(out_image) * p.oh * p.ow * p.out_ld, ty0, tx0,
                             n0);
  if constexpr (!Relu) {
    if (p.partial_stats != nullptr) {
      auto* red = reinterpret_cast<float4*>(s + kTH * kTW * (CT + 8));
      const long cell = (static_cast<long>(image) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
      store_stats<CT, Rows>(s, red, p, p.partial_stats + 2L * cell * p.out_ld, ty0, tx0, n0);
    }
  }
}

// A KH × KH convolution (3 or 1) at stride S, border KH / 2. A stride-2 1 × 1 reads one pixel out of two in a
// stride-1 tile.
template <int Kc, int CT, int KH, int S, int Rows, In I, Acc A, bool Relu = false>
__global__ void __launch_bounds__(kThreads, 2) conv_kernel(Params p) {
  static_assert(Kc % 16 == 0 && CT % 16 == 0 && CT <= 64, "channels by 16");
  static_assert(I == In::kPlain || (KH == 3 && S == 1), "normalization on read: 3 × 3 of stride 1");
  constexpr int kGS = KH == 1 ? 1 : S;
  constexpr int kStep = KH == 1 ? S : 1;
  constexpr int kTaps = KH * KH;
  using G = cn::Geometry<KH, kGS, Rows>;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto* s = reinterpret_cast<__half*>(smem_raw);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int ty0 = static_cast<int>(blockIdx.y) * G::kTH, tx0 = static_cast<int>(blockIdx.x) * kTW;
  const int batch = static_cast<int>(blockIdx.z) / p.tiles;
  const int image = p.first_image + batch, tile = static_cast<int>(blockIdx.z) - batch * p.tiles;
  const __half* in = p.in + static_cast<long>(image) * p.ih * p.iw * p.in_ld;
  const float2* stats = I == In::kNorm ? p.in_stats + static_cast<long>(image) * p.in_ld : nullptr;
  const int kcs = p.cin / 16;
  const uint4* w = p.w + static_cast<long>(tile) * kTaps * kcs * (CT / 16) * 32;
  const int y0 = ty0 * S - KH / 2, x0 = tx0 * S - KH / 2;

  cn::Frag<A> acc[Rows * 2][CT / 8];
#pragma unroll
  for (int f = 0; f < Rows * 2; ++f)
#pragma unroll
    for (int nt = 0; nt < CT / 8; ++nt) acc[f][nt].clear();
#pragma unroll 1
  for (int q = 0; q < p.cin / Kc; ++q) {
    if (q > 0) __syncthreads();  // the previous slice is no longer read
    load_tile<Kc, kGS, kStep, G::kIR, G::kIC, I>(s, p, in, stats, q * Kc, y0, x0);
    if constexpr (I == In::kPlain) cn::cp_async_wait_all();
    __syncthreads();
    cn::accumulate<Kc, CT, KH, kGS, Rows, A>(acc, s, w, q, kcs, 0, kTaps, warp, lane);
  }
  __syncthreads();  // the input tile is no longer read: shared memory receives the output
  finish<CT, Rows, A, Relu>(acc, s, p, image, tile, ty0, tx0, warp, lane);
}

// The stride-2 7 × 7 over the image's three planes: the image piece (13 × 69 pixels for a 4 × 32 tile, pad
// outside the image), then unfolded, thread q filling the row of its output pixel.
template <int CT, Acc A>
__global__ void __launch_bounds__(kThreads, 2) stem_kernel(Params p) {
  using G = cn::Geometry<1, 1, kStemRows>;
  static_assert(G::kTH * kTW == kThreads, "one thread per output pixel");
  constexpr int kPatch = kStemPatchRows * kStemPatchCols;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto* s = reinterpret_cast<__half*>(smem_raw);
  __half* patch = s + kThreads * kStemLds;
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int ty0 = static_cast<int>(blockIdx.y) * G::kTH, tx0 = static_cast<int>(blockIdx.x) * kTW;
  const int batch = static_cast<int>(blockIdx.z) / p.tiles;
  const int image = p.first_image + batch, tile = static_cast<int>(blockIdx.z) - batch * p.tiles;
  const long plane = static_cast<long>(p.ih) * p.iw;
  const __half* in = p.in + 3L * image * plane;
  const int y0 = ty0 * 2 - 3, x0 = tx0 * 2 - 3;
  for (int i = static_cast<int>(threadIdx.x); i < kPatch; i += kThreads) {
    const int y = y0 + i / kStemPatchCols, x = x0 + i % kStemPatchCols;
    const bool ok = y >= 0 && y < p.ih && x >= 0 && x < p.iw;
    const long at = ok ? static_cast<long>(y) * p.iw + x : 0;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const __half mean = __float2half_rn(p.pad[c]);
      __half value = ok ? in[c * plane + at] : mean;
      if (p.normalize_image) {
        const __half centered = __hsub(value, mean);
        value = __float2half_rn(__fdiv_rn(__half2float(centered), p.deviation[c]));
      }
      patch[c * kPatch + i] = value;
    }
  }
  __syncthreads();
  {
    const int py = static_cast<int>(threadIdx.x) / kTW, px = static_cast<int>(threadIdx.x) % kTW;
    const __half* from = patch + 2 * py * kStemPatchCols + 2 * px;
    __half* row = s + threadIdx.x * kStemLds;
    // Value k of the pixel: tap k / 3 (row, column), plane k % 3; zero beyond 147.
    const auto at = [&](int k) -> std::uint32_t {
      if (k >= 7 * 7 * 3) return 0U;
      const int tap = k / 3;
      return __half_as_ushort(from[(k % 3) * kPatch + (tap / 7) * kStemPatchCols + tap % 7]);
    };
#pragma unroll
    for (int k0 = 0; k0 < kStemK; k0 += 8) {
      std::uint32_t w[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) w[j] = at(k0 + 2 * j) | (at(k0 + 2 * j + 1) << 16U);
      *reinterpret_cast<uint4*>(row + k0) = make_uint4(w[0], w[1], w[2], w[3]);
    }
  }
  __syncthreads();
  cn::Frag<A> acc[kStemRows * 2][CT / 8];
#pragma unroll
  for (int f = 0; f < kStemRows * 2; ++f)
#pragma unroll
    for (int nt = 0; nt < CT / 8; ++nt) acc[f][nt].clear();
  const uint4* w = p.w + static_cast<long>(tile) * (kStemK / 16) * (CT / 16) * 32;
  cn::accumulate<kStemK, CT, 1, 1, kStemRows, A>(acc, s, w, 0, kStemK / 16, 0, 1, warp, lane);
  __syncthreads();
  finish<CT, kStemRows, A>(acc, s, p, image, tile, ty0, tx0, warp, lane);
}

}  // namespace kirari::gpu::cuda::gmflow_backbone
