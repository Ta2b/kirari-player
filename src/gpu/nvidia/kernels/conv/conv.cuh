// Sections: Convolution kernels; Resident weights.
//
// Kernels of the native convolutions (first written for the native RIFE, docs/engines.md): a family of FP16
// mma.sync convolutions, built like the native SPAN's (nets/span/native.cuh) but for RIFE's shapes: input
// channels taken in slices of Kc (the input tile and its halo fit under 48 KB), output channels in tiles of
// CT (blockIdx.z), stride 1 or 2, and the 4 × 4 stride-2 transpose seen as four 2 × 2 convolutions, one per
// output phase (blockIdx.z). Sums (Acc) in f16 (the full Tensor Core rate of GeForce cards), in f32 (half the
// rate on GeForce), or mixed: each tap summed in f16, the taps between them in f32. sm_80 and later: mma
// m16n8k16; sm_75 (Turing): two m16n8k8, same fragments.
//
// A block of 4 warps computes Rows rows per warp over 32 columns. The end goes through shared memory: bias
// added, FP16 rounding, then, when writing whole rows, the residual addition and the activation (negative
// slope per channel: LeakyRelu, PRelu, Relu). At stride 2, the input tile is stored even columns then odd
// ones: the 16 rows of an A fragment stay neighbouring pixels in shared memory, without bank conflicts. When
// the grid does not fill the card (the coarse blocks), K is split (ksplit): each block sums a share of the
// taps × slices in f32 into partial, and reduce_kernel finishes the layer. GMFSS's GridNet (docs/engines.md)
// adds a PReLU at read time (in_slope), on the tile in shared memory.

#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <type_traits>

#include "gpu/nvidia/kernels/ptx.cuh"

// --- Convolution kernels ---

namespace kirari::gpu::cuda::conv_native {

inline constexpr int kWarps = 4;
inline constexpr int kThreads = kWarps * 32;
inline constexpr int kTW = 32;

// Input: FP16 NHWC at stride in_ld, or (kImage) three FP16 planes of an image, padded to 16 with zero
// channels.
enum class In : int { kNhwc, kImage, kBlocked8 };
// Output: NHWC at stride out_ld (kNhwc); the phase (py, px) of a transpose, NHWC twice as large (kPhase); or
// the encoder's transpose in 16 channels phase · 4 + c, stored in four planes twice as large (kPlanes4).
enum class Out : int { kNhwc, kPhase, kPlanes4 };

struct Params {
  const __half* in = nullptr;  // NHWC, or planes (kImage)
  int in_ld = 0;               // channels per pixel of in
  long in_plane = 0;           // kImage: elements of a plane
  int ih = 0, iw = 0;          // size of the input
  __half* out = nullptr;
  int out_ld = 0;                // channels per pixel; 4 for the per-pixel encoder
  int out_ch = 0;                // channels written: the padding channels beyond are not
  long out_plane = 0;            // kPlanes4: elements of an output plane
  int oh = 0, ow = 0;            // grid of the convolution (before a transpose's doubling)
  const uint4* w = nullptr;      // packed weights (pack), one pack per blockIdx.z
  const float* bias = nullptr;   // all the channels of the z grid (tile · CT + n)
  const float* slope = nullptr;  // null: no activation
  const __half* skip = nullptr;  // residual: NHWC at stride skip_ld, same grid as the output
  int skip_ld = 0;
  int cin = 0;               // multiple of Kc
  int tiles = 1;             // output tiles per phase
  int ksplit = 1;            // shares of K (blockIdx.z = pack · ksplit + share)
  float* partial = nullptr;  // ksplit > 1: [ksplit][oh · ow][channels of the z grid], f32
  float in_slope = 1.F;      // PReLU of the input, applied to the loaded tile (1: none); the image too
};

// A batch of images (TemporalFix: the six supports): blockIdx.z = image · (z grid per image) + remainder,
// each image in_batch, out_batch and skip_batch elements after the previous one; partial: [batch][ksplit][oh
// · ow][channels]. Kept apart from Params: RIFE's kernels keep their registers.
struct BatchParams : Params {
  int batch = 1;
  long in_batch = 0;
  long out_batch = 0;
  long skip_batch = 0;
};
template <bool Batch>
using ParamsOf = std::conditional_t<Batch, BatchParams, Params>;

// The addresses of image img of the batch; width: channels of the z grid of one image (partial sums).
__device__ __forceinline__ void select_image(BatchParams& p, int img, long width) {
  if (img == 0) return;
  p.in += img * p.in_batch;
  p.out += img * p.out_batch;
  if (p.skip != nullptr) p.skip += img * p.skip_batch;
  if (p.partial != nullptr) p.partial += img * p.ksplit * static_cast<long>(p.oh) * p.ow * width;
}

// Height and width of the input tile (halo included), and bytes of shared memory.
template <int KH, int S, int Rows>
struct Geometry {
  static constexpr int kTH = kWarps * Rows;
  static constexpr int kIR = (kTH - 1) * S + KH;
  static constexpr int kIC = (kTW - 1) * S + KH;
  static constexpr int kEven = (kIC + 1) / 2;  // stride 2: even columns, then odd ones from here
};

// The column in shared memory of column c of the input tile.
template <int S, int IC>
__device__ __forceinline__ int smem_col(int c) {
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

using ptx::cp_async16;
using ptx::cp_async_wait_all;
using ptx::ldmatrix4;
using ptx::mma_f16;
using ptx::mma_f32;
using ptx::smem_u32;
using ptx::to_half2;
using ptx::unpack_half2;

// A layer's sums: f16, mixed (f16 within a tap, f32 from one tap to the next), f32.
enum class Acc : int { kF16, kMixed, kF32 };

// Accumulator of an m16n8 tile: 2 words (4 halves) in f16, 4 floats in f32, both in mixed. promote() finishes
// a tap (nothing outside mixed); pair(h): h = 0, row g, columns 2t and 2t + 1; h = 1, row g + 8.
template <Acc A>
struct Frag;
template <>
struct Frag<Acc::kF16> {
  std::uint32_t r[2];
  __device__ __forceinline__ void clear() { r[0] = r[1] = 0U; }
  __device__ __forceinline__ void mma(const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    mma_f16(r, a, b0, b1);
  }
  __device__ __forceinline__ void promote() {}
  __device__ __forceinline__ float2 pair(int h) const { return unpack_half2(r[h]); }
};
// Mixed: the tap accumulates in f16 in part (Kc products at most, at the full rate), then is added in f32 to
// r. The f16 rounding only applies to the sum of one tap, not to the 9 · cin products of the layer.
template <>
struct Frag<Acc::kMixed> {
  float r[4];
  std::uint32_t part[2];
  __device__ __forceinline__ void clear() {
    r[0] = r[1] = r[2] = r[3] = 0.F;
    part[0] = part[1] = 0U;
  }
  __device__ __forceinline__ void mma(const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    mma_f16(part, a, b0, b1);
  }
  __device__ __forceinline__ void promote() {
    const float2 lo = unpack_half2(part[0]), hi = unpack_half2(part[1]);
    r[0] += lo.x, r[1] += lo.y, r[2] += hi.x, r[3] += hi.y;
    part[0] = part[1] = 0U;
  }
  __device__ __forceinline__ float2 pair(int h) const { return make_float2(r[2 * h], r[2 * h + 1]); }
};
template <>
struct Frag<Acc::kF32> {
  float r[4];
  __device__ __forceinline__ void clear() { r[0] = r[1] = r[2] = r[3] = 0.F; }
  __device__ __forceinline__ void mma(const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    mma_f32(r, a, b0, b1);
  }
  __device__ __forceinline__ void promote() {}
  __device__ __forceinline__ float2 pair(int h) const { return make_float2(r[2 * h], r[2 * h + 1]); }
};

// The slice [c0, c0 + Kc) of the input tile in shared memory, at stride Kc + 8: kIR × kIC pixels whose origin
// is (y0, x0); zeros outside the image.
template <int Kc, int S, int IR, int IC, bool Blocked8 = false, int RingRows = 0>
__device__ __forceinline__ void load_nhwc(__half* s, const Params& p, int c0, int y0, int x0) {
  static_assert(RingRows == 0 || (!Blocked8 && (RingRows & (RingRows - 1)) == 0));
  constexpr int kChunks = Kc / 8, kLds = Kc + 8;
  const std::uint32_t base = smem_u32(s);
  for (int i = static_cast<int>(threadIdx.x); i < IR * IC * kChunks; i += kThreads) {
    const int q = i / kChunks, c = i - q * kChunks;
    const int r = q / IC, col = q - r * IC;
    const int y = y0 + r, x = x0 + col;
    const bool ok = y >= 0 && y < p.ih && x >= 0 && x < p.iw;
    const int memory_y = RingRows == 0 ? y : y & (RingRows - 1);
    const long pixel = static_cast<long>(memory_y) * p.iw + x;
    const long src = Blocked8 ? ((c0 / 8 + c) * p.in_plane + pixel) * 8 : pixel * p.in_ld + c0 + c * 8;
    const __half* from = ok ? p.in + src : p.in;
    const int at = r * IC + smem_col<S, IC>(col);
    cp_async16(base + static_cast<std::uint32_t>((at * kLds + c * 8) * 2), from, ok);
  }
}

// PReLU of slope a over the kPixels pixels of the loaded slice (stride Kc + 8), in place: GMFSS's GridNet
// reads the same sum under two slopes (nets/gmfss/native_net.cu). The halo outside the image stays zero.
template <int Kc, int kPixels>
__device__ __forceinline__ void prelu_tile(__half* s, float a) {
  constexpr int kChunks = Kc / 8, kLds = Kc + 8;
  for (int i = static_cast<int>(threadIdx.x); i < kPixels * kChunks; i += kThreads) {
    const int q = i / kChunks, c = i - q * kChunks;
    auto* v = reinterpret_cast<__half2*>(s + q * kLds + c * 8);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __half22float2(v[j]);
      v[j] = __floats2half2_rn(f.x < 0.F ? f.x * a : f.x, f.y < 0.F ? f.y * a : f.y);
    }
  }
}

// The three planes of an image in 16 channels (3 read, 13 zero), at stride 24.
template <int S, int IR, int IC>
__device__ __forceinline__ void load_image(__half* s, const Params& p, int y0, int x0) {
  constexpr int kLds = 16 + 8;
  const __half zero = __float2half(0.F);
  for (int q = static_cast<int>(threadIdx.x); q < IR * IC; q += kThreads) {
    const int r = q / IC, col = q - r * IC;
    const int y = y0 + r, x = x0 + col;
    __half v[3] = {zero, zero, zero};
    if (y >= 0 && y < p.ih && x >= 0 && x < p.iw) {
      const long at = static_cast<long>(y) * p.iw + x;
#pragma unroll
      for (int c = 0; c < 3; ++c) v[c] = p.in[c * p.in_plane + at];
    }
    __half2 lo = __halves2half2(v[0], v[1]);
    __half2 hi = __halves2half2(v[2], zero);
    uint4* to = reinterpret_cast<uint4*>(s + (r * IC + smem_col<S, IC>(col)) * kLds);
    to[0] =
        make_uint4(*reinterpret_cast<std::uint32_t*>(&lo), *reinterpret_cast<std::uint32_t*>(&hi), 0U, 0U);
    to[1] = make_uint4(0U, 0U, 0U, 0U);
  }
}

// The sums of taps [t0, t1) of a slice: (Kc / 16) k steps per tap, starting from slice q of the packed
// weights. The B fragments of the next step load during the mma of the current step; Ahead: those of the
// whole next tap, from the start of the current tap (a second set of registers). The weights of a wide layer
// do not fit in L1 and come from L2, whose latency exceeds the mma of a single step; the tuning at load time
// chooses, layer by layer, between occupancy and distance. The order of the sums is the same. In mixed sums,
// each tap ends with its carry into f32. acc[f][nt]: fragment f (row f / 2 of the warp, columns 16·(f % 2) to
// + 15), n8 tile nt.
template <int Kc, int CT, int KH, int S, int Rows, Acc A, bool Ahead = false,
          int SharedWidth = Geometry<KH, S, Rows>::kIC>
__device__ __forceinline__ void accumulate(Frag<A> (&acc)[Rows * 2][CT / 8], const __half* s, const uint4* w,
                                           int q, int kcs, int t0, int t1, int warp, int lane) {
  using G = Geometry<KH, S, Rows>;
  static_assert(SharedWidth >= G::kIC);
  constexpr int kLds = Kc + 8, kSub = Kc / 16, kNP = CT / 16, kMF = Rows * 2;
  // ldmatrix.x4: lane l gives row l % 16 of the fragment (the output column), half-K l / 16. At stride 2,
  // these 16 columns are neighbours in the even or odd half of the tile.
  const std::uint32_t base =
      smem_u32(s) + static_cast<std::uint32_t>(((lane & 15) * kLds + (lane >> 4) * 8) * 2);
  const uint4* wl = w + lane;
  const auto fetch = [&](uint4(&b)[kNP], int tap, int sub) {
    const long ks = static_cast<long>(tap) * kcs + q * kSub + sub;
#pragma unroll
    for (int np = 0; np < kNP; ++np) b[np] = __ldg(wl + (ks * kNP + np) * 32);
  };
  // Step sub of tap (dy, col0): the A fragments from the tile, then the mma on the b fragments.
  const auto step = [&](const uint4(&b)[kNP], int dy, int col0, int sub) {
    std::uint32_t a[kMF][4];
#pragma unroll
    for (int f = 0; f < kMF; ++f) {
      const int row = (warp * Rows + (f >> 1)) * S + dy;
      const int col = 16 * (f & 1) + col0;
      ldmatrix4(a[f], base + static_cast<std::uint32_t>(((row * SharedWidth + col) * kLds + sub * 16) * 2));
    }
#pragma unroll
    for (int f = 0; f < kMF; ++f)
#pragma unroll
      for (int np = 0; np < kNP; ++np) {
        acc[f][2 * np].mma(a[f], b[np].x, b[np].y);
        acc[f][2 * np + 1].mma(a[f], b[np].z, b[np].w);
      }
  };
  const auto promote = [&] {
#pragma unroll
    for (int f = 0; f < kMF; ++f)
#pragma unroll
      for (int nt = 0; nt < CT / 8; ++nt) acc[f][nt].promote();
  };
  if constexpr (Ahead) {
    uint4 b[kSub][kNP];  // the next tap
#pragma unroll
    for (int sub = 0; sub < kSub; ++sub) fetch(b[sub], t0, sub);
#pragma unroll 1
    for (int tap = t0; tap < t1; ++tap) {
      const int dy = tap / KH, dx = tap - dy * KH;
      const int col0 = S == 1 ? dx : ((dx & 1) != 0 ? G::kEven : 0) + (dx >> 1);
      uint4 cur[kSub][kNP];
#pragma unroll
      for (int sub = 0; sub < kSub; ++sub)
#pragma unroll
        for (int np = 0; np < kNP; ++np) cur[sub][np] = b[sub][np];
      if (tap + 1 < t1)
#pragma unroll
        for (int sub = 0; sub < kSub; ++sub) fetch(b[sub], tap + 1, sub);
#pragma unroll
      for (int sub = 0; sub < kSub; ++sub) step(cur[sub], dy, col0, sub);
      promote();
    }
  } else {
    uint4 b[kNP];
    fetch(b, t0, 0);
#pragma unroll 1
    for (int tap = t0; tap < t1; ++tap) {
      const int dy = tap / KH, dx = tap - dy * KH;
      const int col0 = S == 1 ? dx : ((dx & 1) != 0 ? G::kEven : 0) + (dx >> 1);
#pragma unroll
      for (int sub = 0; sub < kSub; ++sub) {
        uint4 next[kNP];
#pragma unroll
        for (int np = 0; np < kNP; ++np) next[np] = b[np];
        if (sub + 1 < kSub)
          fetch(next, tap, sub + 1);
        else if (tap + 1 < t1)
          fetch(next, tap + 1, 0);
        step(b, dy, col0, sub);
#pragma unroll
        for (int np = 0; np < kNP; ++np) b[np] = next[np];
      }
      promote();
    }
  }
}

// Bias from acc to o (stride CT + 8), FP16 rounding.
template <int CT, int Rows, Acc A>
__device__ __forceinline__ void stage(const Frag<A> (&acc)[Rows * 2][CT / 8], __half* o, const float* bias,
                                      int warp, int lane) {
  constexpr int kLdo = CT + 8;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int f = 0; f < Rows * 2; ++f) {
    const int q0 = (warp * Rows + (f >> 1)) * kTW + 16 * (f & 1) + g;
#pragma unroll
    for (int nt = 0; nt < CT / 8; ++nt) {
      const int ch = nt * 8 + 2 * t;
      const float2 b = __ldg(reinterpret_cast<const float2*>(bias + ch));
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float2 v = acc[f][nt].pair(h);
        *reinterpret_cast<__half2*>(o + (q0 + 8 * h) * kLdo + ch) = to_half2(v.x + b.x, v.y + b.y);
      }
    }
  }
}

__device__ __forceinline__ float2 add_residual_pair(__half2 biased, __half2 skip) {
  const float2 a = __half22float2(biased), b = __half22float2(skip);
  return make_float2(a.x + b.x, a.y + b.y);
}

__device__ __forceinline__ float2 activate_pair(float2 v, float2 slope) {
  return make_float2(v.x < 0.F ? v.x * slope.x : v.x, v.y < 0.F ? v.y * slope.y : v.y);
}

// Eight channels of a pixel: + residual, then activation; n: first channel in the layer's grid.
__device__ __forceinline__ uint4 finish8(uint4 v, const Params& p, long pixel, int n) {
  std::uint32_t w[4] = {v.x, v.y, v.z, v.w};
  if (p.skip == nullptr && p.slope == nullptr) return v;
  const uint4 sk = p.skip != nullptr ? __ldg(reinterpret_cast<const uint4*>(p.skip + pixel * p.skip_ld + n))
                                     : make_uint4(0U, 0U, 0U, 0U);
  const std::uint32_t s[4] = {sk.x, sk.y, sk.z, sk.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    __half2 h, k;
    *reinterpret_cast<std::uint32_t*>(&h) = w[j];
    *reinterpret_cast<std::uint32_t*>(&k) = s[j];
    float2 f = add_residual_pair(h, k);
    if (p.slope != nullptr) f = activate_pair(f, __ldg(reinterpret_cast<const float2*>(p.slope + n + 2 * j)));
    h = to_half2(f.x, f.y);
    w[j] = *reinterpret_cast<std::uint32_t*>(&h);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

// The output tile, from shared memory (stride CT + 8), in whole rows.
template <int CT, int Rows, Out O>
__device__ __forceinline__ void store(const __half* o, const Params& p, int ty0, int tx0, int phase, int n0) {
  constexpr int kTH = kWarps * Rows, kLdo = CT + 8;
  if constexpr (O == Out::kPlanes4) {
    // 16 channels phase · 4 + c: for each plane c and each row py, the two columns px of a word.
    const int w2 = 2 * p.ow;
    for (int q = static_cast<int>(threadIdx.x); q < kTH * kTW; q += kThreads) {
      const int y = ty0 + q / kTW, x = tx0 + q % kTW;
      if (y >= p.oh || x >= p.ow) continue;
      const __half* v = o + q * kLdo;
      if (p.out_ld == 4) {
        // The two horizontal phases already follow each other in shared memory.
        auto* dst = reinterpret_cast<uint4*>(p.out + 4 * (static_cast<long>(2 * y) * w2 + 2 * x));
        *dst = *reinterpret_cast<const uint4*>(v);
        dst[w2 / 2] = *reinterpret_cast<const uint4*>(v + 8);
        continue;
      }
#pragma unroll
      for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int py = 0; py < 2; ++py) {
          const __half2 pair = __halves2half2(v[(py * 2) * 4 + c], v[(py * 2 + 1) * 4 + c]);
          *reinterpret_cast<__half2*>(p.out + c * p.out_plane + static_cast<long>(2 * y + py) * w2 + 2 * x) =
              pair;
        }
    }
  } else {
    constexpr int kChunks = CT / 8;
    const int py = phase >> 1, px = phase & 1;
    for (int i = static_cast<int>(threadIdx.x); i < kTH * kTW * kChunks; i += kThreads) {
      const int q = i / kChunks, c = i - q * kChunks;
      const int y = ty0 + q / kTW, x = tx0 + q % kTW;
      const int n = n0 + c * 8;
      if (y >= p.oh || x >= p.ow || n >= p.out_ch) continue;
      uint4 v = *reinterpret_cast<const uint4*>(o + q * kLdo + c * 8);
      long pixel;
      if constexpr (O == Out::kPhase) {
        pixel = static_cast<long>(2 * y + py) * (2 * p.ow) + 2 * x + px;
      } else {
        pixel = static_cast<long>(y) * p.ow + x;
        v = finish8(v, p, pixel, n);
      }
      *reinterpret_cast<uint4*>(p.out + pixel * p.out_ld + n) = v;
    }
  }
}

// Split K: this block's partial sums, in f32, at channel z · CT + n of the z grid, for share kz.
template <int CT, int Rows, Acc A, bool Batch = false>
__device__ __forceinline__ void spill(const Frag<A> (&acc)[Rows * 2][CT / 8], const ParamsOf<Batch>& p,
                                      int ty0, int tx0, int z, int kz, int warp, int lane) {
  const int g = lane >> 2, t = lane & 3;
  const long pixels = static_cast<long>(p.oh) * p.ow;
  long width = static_cast<long>(gridDim.z);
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
      for (int nt = 0; nt < CT / 8; ++nt) *reinterpret_cast<float2*>(at + nt * 8) = acc[f][nt].pair(h);
    }
  }
}

// The end of a split-K layer: sum of the shares, bias, FP16 rounding, then as store (residual and activation,
// or a transpose's phase). One thread per pixel and per eight channels of the z grid (width); blockIdx.y: the
// batch's image (Batch).
template <Out O, bool Batch = false>
__global__ void reduce_kernel(ParamsOf<Batch> p, int width) {
  if constexpr (Batch) select_image(p, static_cast<int>(blockIdx.y), width);
  const long pixels = static_cast<long>(p.oh) * p.ow;
  const int groups = width / 8;
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= pixels * groups) return;
  const long pixel = i / groups;
  const int ch = static_cast<int>(i - pixel * groups) * 8;
  const int per_phase = O == Out::kPhase ? width / 4 : width;
  const int phase = ch / per_phase, n = ch - phase * per_phase;
  if (n >= p.out_ch) return;
  float sum[8] = {};
  for (int k = 0; k < p.ksplit; ++k) {
    const auto* from = reinterpret_cast<const float4*>(p.partial + (k * pixels + pixel) * width + ch);
    const float4 lo = from[0], hi = from[1];
    sum[0] += lo.x, sum[1] += lo.y, sum[2] += lo.z, sum[3] += lo.w;
    sum[4] += hi.x, sum[5] += hi.y, sum[6] += hi.z, sum[7] += hi.w;
  }
  std::uint32_t w[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const __half2 h = to_half2(sum[2 * j] + p.bias[ch + 2 * j], sum[2 * j + 1] + p.bias[ch + 2 * j + 1]);
    w[j] = *reinterpret_cast<const std::uint32_t*>(&h);
  }
  uint4 v = make_uint4(w[0], w[1], w[2], w[3]);
  long at = pixel;
  if constexpr (O == Out::kPhase) {
    const long y = pixel / p.ow, x = pixel - y * p.ow;
    at = (2 * y + (phase >> 1)) * (2L * p.ow) + 2 * x + (phase & 1);
  } else {
    v = finish8(v, p, pixel, n);
  }
  *reinterpret_cast<uint4*>(p.out + at * p.out_ld + n) = v;
}

// The sums of a conv_kernel block (or of a kernel that finishes otherwise) in acc: the output tile of origin
// (ty0, tx0), the weight pack z (phase · tiles + tile), share kz of K; s, the shared memory of the input
// tile. KH = 3: 3 × 3 with border 1, stride S. KH = 2 (S = 1): phase z / tiles of a 4 × 4 stride-2 transpose,
// whose two taps per axis are at offsets py - 1 and py.
template <int Kc, int CT, int KH, int S, int Rows, In I, Acc A, bool Ahead, int RingRows = 0>
__device__ __forceinline__ void conv_sums(Frag<A> (&acc)[Rows * 2][CT / 8], __half* s, const Params& p,
                                          int ty0, int tx0, int z, int kz, int warp, int lane) {
  using G = Geometry<KH, S, Rows>;
  const int phase = z / p.tiles;
  const int origin_y = KH == 2 ? (phase >> 1) - 1 : -1;
  const int origin_x = KH == 2 ? (phase & 1) - 1 : -1;
  const int kcs = p.cin / 16;
  const uint4* w = p.w + static_cast<long>(z) * KH * KH * kcs * (CT / 16) * 32;

#pragma unroll
  for (int f = 0; f < Rows * 2; ++f)
#pragma unroll
    for (int nt = 0; nt < CT / 8; ++nt) acc[f][nt].clear();

  // The K units (slice · taps + tap) of this share: [u0, u1).
  constexpr int kTaps = KH * KH;
  const int units = p.cin / Kc * kTaps;
  const int u0 = kz * units / p.ksplit, u1 = (kz + 1) * units / p.ksplit;
#pragma unroll 1
  for (int q = u0 / kTaps; q * kTaps < u1; ++q) {
    if (q > u0 / kTaps) __syncthreads();  // the previous slice is no longer read
    if constexpr (I == In::kImage) {
      load_image<S, G::kIR, G::kIC>(s, p, ty0 * S + origin_y, tx0 * S + origin_x);
    } else {
      load_nhwc<Kc, S, G::kIR, G::kIC, I == In::kBlocked8, RingRows>(s, p, q * Kc, ty0 * S + origin_y,
                                                                     tx0 * S + origin_x);
      cp_async_wait_all();
    }
    __syncthreads();
    if (p.in_slope != 1.F) {
      prelu_tile<Kc, G::kIR * G::kIC>(s, p.in_slope);
      __syncthreads();
    }
    const int t0 = u0 > q * kTaps ? u0 - q * kTaps : 0;
    const int t1 = u1 - q * kTaps < kTaps ? u1 - q * kTaps : kTaps;
    accumulate<Kc, CT, KH, S, Rows, A, Ahead>(acc, s, w, q, kcs, t0, t1, warp, lane);
  }
}

// A convolution (conv_sums), finished in shared memory (stage) then written (store), or its partial sums
// (spill) when K is split. Batch: a batch of images (BatchParams); without it, RIFE keeps its former
// registers.
template <int Kc, int CT, int KH, int S, int Rows, In I, Out O, Acc A, bool Ahead = false, bool Batch = false>
__global__ void __launch_bounds__(kThreads, 2) conv_kernel(ParamsOf<Batch> p) {
  static_assert(Kc % 16 == 0 && CT % 16 == 0, "channels by 16");
  static_assert(I != In::kImage || Kc == 16, "the frame fits in one slice of 16 channels");
  static_assert(O != Out::kPlanes4 || CT == 16, "the encoder's transposed one: 16 channels");
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto* s = reinterpret_cast<__half*>(smem_raw);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int ty0 = static_cast<int>(blockIdx.y) * kWarps * Rows, tx0 = static_cast<int>(blockIdx.x) * kTW;
  int zb = static_cast<int>(blockIdx.z);
  if constexpr (Batch) {
    const int per = static_cast<int>(gridDim.z) / p.batch;  // z blocks of one image of the batch
    const int img = zb / per;
    zb -= img * per;
    select_image(p, img, static_cast<long>(per / p.ksplit) * CT);
  }
  const int z = zb / p.ksplit, kz = zb - z * p.ksplit;
  const int phase = z / p.tiles, tile = z - phase * p.tiles;

  Frag<A> acc[Rows * 2][CT / 8];
  conv_sums<Kc, CT, KH, S, Rows, I, A, Ahead>(acc, s, p, ty0, tx0, z, kz, warp, lane);
  if (p.ksplit > 1) {
    spill<CT, Rows, A, Batch>(acc, p, ty0, tx0, z, kz, warp, lane);
    return;
  }
  __syncthreads();  // the input tile is no longer read: shared memory receives the output
  const int n0 = tile * CT;
  stage<CT, Rows, A>(acc, s, p.bias + static_cast<long>(phase) * p.tiles * CT + n0, warp, lane);
  __syncthreads();
  store<CT, Rows, O>(s, p, ty0, tx0, phase, n0);
}

}  // namespace kirari::gpu::cuda::conv_native

// --- Resident weights ---

// The C32 residual is the central pixel of the input already loaded for each MMA.

namespace kirari::gpu::cuda::conv_native::resident {
inline constexpr int kChannels = 32, kPitch = kChannels + 8;

template <int Rows>
__device__ __forceinline__ __half* at_center(__half* tile, int y, int x, int channel) {
  return tile + ((y + 1) * Geometry<3, 1, Rows>::kIC + x + 1) * kPitch + channel;
}

template <int Rows, Acc A>
__device__ __forceinline__ void stage_resident(const Frag<A> (&acc)[2 * Rows][kChannels / 8], __half* tile,
                                               const Params& p, int warp, int lane) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int n = 0; n < kChannels / 8; ++n) {
    const int ch = n * 8 + 2 * t;
    const float2 bias = __ldg(reinterpret_cast<const float2*>(p.bias + ch));
    const float2 slope = __ldg(reinterpret_cast<const float2*>(p.slope + ch));
#pragma unroll
    for (int fragment = 0; fragment < 2 * Rows; ++fragment) {
      const int y = warp * Rows + (fragment >> 1);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int x = 16 * (fragment & 1) + g + 8 * h;
        auto* skip = reinterpret_cast<__half2*>(at_center<Rows>(tile, y, x, ch));
        const float2 sum = acc[fragment][n].pair(h);
        const __half2 biased = to_half2(sum.x + bias.x, sum.y + bias.y);
        const float2 active = activate_pair(add_residual_pair(biased, *skip), slope);
        *skip = to_half2(active.x, active.y);
      }
    }
  }
}

template <int Rows, Acc A>
__global__ void __launch_bounds__(kThreads, 2) resident_residual_kernel(Params p) {
  using Stripe = Geometry<3, 1, Rows>;
  extern __shared__ __align__(16) unsigned char storage[];
  auto* tile = reinterpret_cast<__half*>(storage);
  const int top = static_cast<int>(blockIdx.y) * Stripe::kTH;
  const int left = static_cast<int>(blockIdx.x) * kTW;
  const int tid = static_cast<int>(threadIdx.x), warp = tid / 32, lane = tid % 32;
  Frag<A> acc[2 * Rows][kChannels / 8];
#pragma unroll
  for (auto& fragment : acc)
#pragma unroll
    for (auto& channels : fragment) channels.clear();

  load_nhwc<kChannels, 1, Stripe::kIR, Stripe::kIC>(tile, p, 0, top - 1, left - 1);
  cp_async_wait_all();
  __syncthreads();
  accumulate<kChannels, kChannels, 3, 1, Rows, A>(acc, tile, p.w, 0, kChannels / 16, 0, 9, warp, lane);
  __syncthreads();
  stage_resident<Rows>(acc, tile, p, warp, lane);
  __syncthreads();

  constexpr int kVectors = kChannels / 8;
  for (int i = tid; i < Stripe::kTH * kTW * kVectors; i += kThreads) {
    const int pixel = i / kVectors, ch = (i % kVectors) * 8;
    const int y = pixel / kTW, x = pixel % kTW;
    if (top + y >= p.oh || left + x >= p.ow) continue;
    auto* out = p.out + (static_cast<long>(top + y) * p.ow + left + x) * p.out_ld + ch;
    *reinterpret_cast<uint4*>(out) = *reinterpret_cast<const uint4*>(at_center<Rows>(tile, y, x, ch));
  }
}

template <int Rows, Acc A>
void launch(dim3 grid, int smem, cudaStream_t stream, const Params& p) {
  resident_residual_kernel<Rows, A><<<grid, kThreads, static_cast<std::size_t>(smem), stream>>>(p);
}
}  // namespace kirari::gpu::cuda::conv_native::resident
