// Sections: Kernels and parameters; Convolution; Gate and concatenation; Vertical concatenation.
//
// Kernels of the native FP16 SPAN (docs/engines.md), written without CUTLASS: a single family of
// convolutions, FP16 mma.sync m16n8k16 with sums in f16 or in f32 (Acc).
//
// A block of 4 warps computes a tile of kTH × kTW output pixels and all the columns. The input tile, halo
// included, is copied once into shared memory by cp.async (zeros outside the image), at a stride of Cin + 8
// halves: the eight rows of an ldmatrix matrix fall on distinct banks. The weights are packed once, at
// upload, in the order of the mma's B fragments (pack_weights): one 16-byte __ldg per lane gives two n8
// tiles, coalesced over the warp. The output goes through shared memory to be written in whole rows.
//
// Epilogue modes:
//   kPlain: bias (+ Relu), NHWC FP16 output;
//   kGate: end of a SPAN block, (v + x) · tanh(W1·v + b1), the 1×1 computed from the accumulators;
//   kPixel: to_pixel, fused DepthToSpace(4), NCHW FP16 output and/or ring slot.
// Inputs: kNhwc (one or more NHWC sources summed over K: conv_cat reads the four tensors without
// concatenation) or kImage (conv_1: the NCHW FP16 image unshuffled at load, 12 channels + 4 zero). The kernel
// (conv_kernel) and its shared-weight loop are in nets/span/native.cuh.

#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <type_traits>
#include <vector>

#include "gpu/nvidia/io/pixel_kernels.cuh"
#include "gpu/nvidia/io/ring_surface.h"
#include "gpu/nvidia/kernels/ptx.cuh"

// --- Kernels and parameters ---

namespace kirari::gpu::cuda::span_native {

inline constexpr int kWarps = 4;
inline constexpr int kThreads = kWarps * 32;
inline constexpr int kTW = 32;              // tile width: two m16 fragments per row
inline constexpr int kRows = 2;             // output rows per warp
inline constexpr int kTH = kWarps * kRows;  // tile height
inline constexpr int kMF = kRows * 2;       // m16 fragments per warp
inline constexpr int kPixel = 48;           // outputs of to_pixel
inline constexpr int kImageCh = 16;         // channels of conv_1 (12 + 4 zero)

enum class Mode : int { kPlain, kGate, kPixel };
enum class Src : int { kNhwc, kImage };

struct Params {
  const __half* in[4] = {};      // NHWC sources (kNhwc), or in[0] the NCHW image 3×2fh×2fw (kImage)
  __half* out = nullptr;         // NHWC Cout, or (kPixel) NCHW 3×4fh×4fw, or null
  const uint4* w = nullptr;      // packed weights (pack_weights)
  const float* bias = nullptr;   // Cout floats
  const uint4* w1 = nullptr;     // kGate: the 1×1 packed the same way
  const float* b1 = nullptr;     // kGate: its bias
  const __half* skip = nullptr;  // kGate: x, NHWC Cin
  int fh = 0, fw = 0;            // size of the convolution (half resolution)
  // Rows [y0, y1) of the output that the launch computes (bands, docs/engines.md); y1 = 0: all. The grid
  // covers these rows only; the reads take the whole image (halo outside the band).
  int y0 = 0, y1 = 0;
  // Pixel stride of the sources and of out in halves; 0: Cin and Cout.
  int in_ld = 0, out_ld = 0;
  // f16 sums: word set to 1 when a sum overflowed (clamped the same way, sums); null: nothing is recorded. No
  // caller sets it since FP8 was removed, but without this write ptxas 13.5 picks 80 registers and spills 12
  // bytes on sm_120 (conv_1, shared weights): removing it needs a measurement on an RTX 50. Kept, the machine
  // code stays the same as before on the four architectures.
  int* overflow = nullptr;
  RingSurface surface{};  // kPixel: ring slot, object 0: none
  int surf_w = 0, surf_h = 0;
  // Moving tiles (kernels/spec/span_tiles.h): one bit per kTH × kTW tile of the launch's grid, row by row; a
  // block whose bit is zero exits without reading or writing anything. Null: all tiles. Only on the whole
  // image (y0 = 0, y1 = 0): a band's grid is not that of the tiles.
  int input_row_mask[4] = {-1, -1, -1, -1};  // full buffers: -1
  int output_row_mask = -1, skip_row_mask = -1;
  const std::uint32_t* mask = nullptr;
  const uint4* outside = nullptr;  // kRuns: the pixel around the image, Cin halves (centred.h)
};

// The end of the written rows: y1, or the whole image.
__host__ __device__ __forceinline__ int row_end(const Params& p) {
  return p.y1 > 0 && p.y1 < p.fh ? p.y1 : p.fh;
}

// The input tile in shared memory: Cin / 8 pieces of 16 bytes per pixel, at a stride of kPitch pieces. The
// eight rows of an ldmatrix matrix (eight consecutive pixels) must fall on distinct banks: an odd stride
// gives that (one padding piece per pixel, the original layout). Shared (shared weights, conv_kernel): at 64
// channels, the tile has no room for the padding next to the weights; it is stored without it, piece c of
// pixel p at place c ^ (p % 8).
template <int Cin, bool Shared, bool Compact = false>
struct Tile {
  static constexpr int kChunks = Cin / 8;
  static constexpr bool kSwizzle = Shared && kChunks % 8 == 0;
  static constexpr int kPitch = kSwizzle ? kChunks : kChunks + 1;
  // The byte of piece c of pixel p.
  __host__ __device__ static constexpr int at(int p, int c) {
    if constexpr (Compact) {
      // Bijective by groups of eight 16-byte blocks: the contiguous write and the ldmatrix read of a channel
      // of eight pixels visit eight banks.
      static_assert(Cin == 48 && !Shared);
      const int i = p * kChunks + c;
      return (i ^ ((i >> 3) & 1)) * 16;
    }
    return (p * kPitch + (kSwizzle ? c ^ (p & 7) : c)) * 16;
  }
};

// The weights of a k step (Cout outputs × 16 inputs) of the shared weights, two steps in shared memory.
constexpr int weight_stage_bytes(int cout) {
  return cout * 16 * 2;
}

// Bytes of shared memory of a kernel: the input tile (halo included), plus two weight steps if they are
// shared, or the output, whichever is larger.
constexpr int smem_bytes(int cin, int cout, int taps, bool shared = false) {
  const int halo = taps == 9 ? 2 : 0;
  const int chunks = cin / 8, pitch = shared && chunks % 8 == 0 ? chunks : chunks + 1;  // Tile::kPitch
  const int in = (kTH + halo) * (kTW + halo) * pitch * 16 + (shared ? 2 * weight_stage_bytes(cout) : 0);
  const int out = kTH * kTW * (cout + 8) * 2 + (cin == cout && taps == 9 ? cout * cout * 2 : 0);  // + 1×1
  return in > out ? in : out;
}

using ptx::cp_async16;
using ptx::cp_async_wait_all;
using ptx::ldmatrix4;
using ptx::lds128;
using ptx::mma_f16;
using ptx::mma_f32;
using ptx::smem_u32;
using ptx::to_half2;
using ptx::unpack_half2;

// The sums of a convolution:
//   kF16: in f16, the full Tensor Core rate of GeForce cards;
//   kF32: in f32, half that rate: the f32 of the Quality level hits the compute limit there.
//   kRuns: in f16 from zero over a run of products, then added in f32: the rate of f16, for roundings that
//     follow the size of a run instead of that of the whole sum. For values around zero (centred.h).
// Runs of a single mma lost on the bench: 14.39 ms and 71.5 dB against 14.74 ms and 77.9 dB in f32.
enum class Acc : int { kF16, kF32, kRuns };

// Accumulator of an m16n8 tile: 2 words (4 halves) in f16, 4 floats in f32. sm_80 and later: mma m16n8k16;
// sm_75 (Turing): two m16n8k8 (a0 a1 / b0: k 0-7; a2 a3 / b1: k 8-15), same fragments.
template <Acc A>
struct Frag;
template <>
struct Frag<Acc::kF16> {
  std::uint32_t r[2];
  __device__ __forceinline__ void clear() { r[0] = r[1] = 0U; }
  __device__ __forceinline__ void mma(const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    mma_f16(r, a, b0, b1);
  }
  // h = 0: row g, columns 2t and 2t + 1; h = 1: row g + 8.
  __device__ __forceinline__ float2 pair(int h) const { return unpack_half2(r[h]); }
  __device__ __forceinline__ void end_run() {}
};
template <>
struct Frag<Acc::kRuns> {
  float r[4];
  std::uint32_t part[2];  // the run
  __device__ __forceinline__ void clear() {
    r[0] = r[1] = r[2] = r[3] = 0.F;
    part[0] = part[1] = 0U;
  }
  __device__ __forceinline__ void mma(const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    mma_f16(part, a, b0, b1);
  }
  __device__ __forceinline__ void end_run() {
    const float2 low = unpack_half2(part[0]), high = unpack_half2(part[1]);
    r[0] += low.x;
    r[1] += low.y;
    r[2] += high.x;
    r[3] += high.y;
    part[0] = part[1] = 0U;
  }
  __device__ __forceinline__ float2 pair(int h) const { return make_float2(r[2 * h], r[2 * h + 1]); }
};
template <>
struct Frag<Acc::kF32> {
  float r[4];
  __device__ __forceinline__ void end_run() {}
  __device__ __forceinline__ void clear() { r[0] = r[1] = r[2] = r[3] = 0.F; }
  __device__ __forceinline__ void mma(const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
    mma_f32(r, a, b0, b1);
  }
  __device__ __forceinline__ float2 pair(int h) const { return make_float2(r[2 * h], r[2 * h + 1]); }
};

// Two sums of the accumulator (row g or g + 8, pair). In f16, an overflowed sum, infinite or NaN (an overflow
// of both signs), is clamped to ±65504, NaN to 0; hit records it.
template <Acc A>
__device__ __forceinline__ float2 sums(const Frag<A>& frag, int h, bool& hit) {
  float2 s = frag.pair(h);
  if constexpr (A == Acc::kF16) {
    if (!isfinite(s.x) || !isfinite(s.y)) {
      hit = true;
      s.x = isnan(s.x) ? 0.F : fmaxf(fminf(s.x, 65504.F), -65504.F);
      s.y = isnan(s.y) ? 0.F : fmaxf(fminf(s.y, 65504.F), -65504.F);
    }
  } else {
    static_cast<void>(hit);
  }
  return s;
}

// Same bound as fixed_pair<true> of vertical Winograd.
__device__ __forceinline__ float2 packed_sums_no_status(const Frag<Acc::kF16>& frag, int h) {
  const auto& v = reinterpret_cast<const __half2&>(frag.r[h]);
  const auto bounded = __hmin2(__hmax2(v, __float2half2_rn(-65504.F)), __float2half2_rn(65504.F));
  return unpack_half2(reinterpret_cast<const unsigned&>(bounded) & __heq2_mask(v, v));
}

__device__ __forceinline__ std::uint32_t pack_half2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<std::uint32_t*>(&h);
}

__device__ __forceinline__ float tanh_approx(float x) {
  float y;
  asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// The NHWC tile of src in shared memory, stored according to Tile: (Height + 2h) × (kTW + 2h) pixels whose
// origin is (ty0 - h, tx0 - h); zeros outside the image.
template <int Cin, int Halo, bool Shared = false, int Height = kTH, bool Rolling = false,
          bool Compact = false, bool Outside = false>
__device__ __forceinline__ void load_nhwc(__half* s, const __half* src, int ld, int fh, int fw, int ty0,
                                          int tx0, int row_mask = -1, const uint4* outside = nullptr) {
  constexpr int kChunks = Cin / 8, kSW = kTW + 2 * Halo, kPix = (Height + 2 * Halo) * kSW;
  const std::uint32_t base = smem_u32(s);
  for (int i = static_cast<int>(threadIdx.x); i < kPix * kChunks; i += kThreads) {
    const int p = i / kChunks, c = i - p * kChunks;
    const int y = ty0 - Halo + p / kSW, x = tx0 - Halo + p % kSW;
    const bool ok = y >= 0 && y < fh && x >= 0 && x < fw;
    const int row = Rolling ? y & row_mask : y;
    const __half* from = ok ? src + (static_cast<long>(row) * fw + x) * ld + c * 8 : src;
    if constexpr (Outside)
      if (!ok) {
        const int at = Tile<Cin, Shared, Compact>::at(p, c);
        *reinterpret_cast<uint4*>(reinterpret_cast<char*>(s) + at) = __ldg(outside + c);
        continue;
      }
    cp_async16(base + static_cast<std::uint32_t>(Tile<Cin, Shared, Compact>::at(p, c)), from, ok);
  }
}

// conv_1: the NCHW image 3 × 2fh × 2fw unshuffled at load, channel c·4 + a·2 + b = plane c, row 2y + a,
// column 2x + b (SPAN's unshuffle), channels 12 to 15 zero. Halo of 1.
__device__ __forceinline__ void load_image(__half* s, const __half* img, int fh, int fw, int ty0, int tx0) {
  constexpr int kSW = kTW + 2, kPix = (kTH + 2) * kSW, kLds = kImageCh + 8;
  const long width = 2L * fw, plane = 2L * fh * width;
  for (int p = static_cast<int>(threadIdx.x); p < kPix; p += kThreads) {
    const int y = ty0 - 1 + p / kSW, x = tx0 - 1 + p % kSW;
    std::uint32_t v[8] = {0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U};
    if (y >= 0 && y < fh && x >= 0 && x < fw) {
#pragma unroll
      for (int c = 0; c < 3; ++c)
#pragma unroll
        for (int a = 0; a < 2; ++a)
          v[c * 2 + a] =
              __ldg(reinterpret_cast<const unsigned int*>(img + c * plane + (2L * y + a) * width + 2L * x));
    }
    uint4* to = reinterpret_cast<uint4*>(s + p * kLds);
    to[0] = make_uint4(v[0], v[1], v[2], v[3]);
    to[1] = make_uint4(v[4], v[5], v[6], v[7]);
  }
}

// The sums of a source over the tile: K = taps × Cin, from step ks0 of the packed weights. acc[f][nt]:
// fragment f (row f / 2 of the warp, columns 16·(f % 2) to + 15), n8 tile nt.
template <int Cin, int Cout, int Taps, Acc A, bool Compact = false>
__device__ __forceinline__ void accumulate(Frag<A> (&acc)[kMF][Cout / 8], const __half* s, const uint4* w,
                                           int ks0, int warp, int lane) {
  constexpr int kHalo = Taps == 9 ? 1 : 0, kSW = kTW + 2 * kHalo, kLds = Cin + 8;
  constexpr int kKC = Cin / 16, kNP = Cout / 16, kKS = Taps * kKC;
  // ldmatrix.x4: lane l gives row l % 16 of the fragment, half-K l / 16.
  const std::uint32_t base =
      smem_u32(s) +
      static_cast<std::uint32_t>(((warp * kRows * kSW + (lane & 15)) * kLds + (lane >> 4) * 8) * 2);
  const uint4* wl = w + static_cast<long>(ks0) * kNP * 32 + lane;
  uint4 bc[kNP];
#pragma unroll
  for (int np = 0; np < kNP; ++np) bc[np] = __ldg(wl + np * 32);
#pragma unroll 1
  for (int tap = 0; tap < Taps; ++tap) {
    const int dy = tap / 3, dx = tap - dy * 3;
#pragma unroll
    for (int kc = 0; kc < kKC; ++kc) {
      const int ks = tap * kKC + kc;
      const int next = ks + 1 < kKS ? ks + 1 : ks;
      uint4 bn[kNP];
#pragma unroll
      for (int np = 0; np < kNP; ++np) bn[np] = __ldg(wl + (static_cast<long>(next) * kNP + np) * 32);
      std::uint32_t a[kMF][4];
#pragma unroll
      for (int f = 0; f < kMF; ++f) {
        if constexpr (Compact) {
          const int p = (warp * kRows + (f >> 1) + dy) * kSW + (lane & 15) + 16 * (f & 1) + dx;
          ldmatrix4(a[f], smem_u32(s) + static_cast<std::uint32_t>(
                                            Tile<Cin, false, true>::at(p, 2 * kc + (lane >> 4))));
        } else {
          ldmatrix4(a[f], base + static_cast<std::uint32_t>(
                                     (((f >> 1) + dy) * kSW + 16 * (f & 1) + dx) * kLds * 2 + kc * 32));
        }
      }
#pragma unroll
      for (int f = 0; f < kMF; ++f)
#pragma unroll
        for (int np = 0; np < kNP; ++np) {
          acc[f][2 * np].mma(a[f], bc[np].x, bc[np].y);
          acc[f][2 * np + 1].mma(a[f], bc[np].z, bc[np].w);
        }
#pragma unroll
      for (int np = 0; np < kNP; ++np) bc[np] = bn[np];
    }
  }
}

// The same with sums in runs: a tap of a fragment in f16, from zero, then added in f32. One fragment after
// the other within a tap, so that the f16 sums of one alone wait in registers; a run is added while the
// products of the next one are under way.
template <int Cin, int Cout, int Taps>
__device__ __forceinline__ void accumulate_runs(Frag<Acc::kF32> (&acc)[kMF][Cout / 8], const __half* s,
                                                const uint4* w, int warp, int lane) {
  constexpr int kHalo = Taps == 9 ? 1 : 0, kSW = kTW + 2 * kHalo, kLds = Cin + 8;
  constexpr int kKC = Cin / 16, kNP = Cout / 16, kNT = Cout / 8;
  const std::uint32_t base =
      smem_u32(s) +
      static_cast<std::uint32_t>(((warp * kRows * kSW + (lane & 15)) * kLds + (lane >> 4) * 8) * 2);
  const uint4* const from = w + lane;
  const auto weights = [&](int step, uint4(&to)[kNP]) {
#pragma unroll
    for (int np = 0; np < kNP; ++np) to[np] = __ldg(from + (static_cast<long>(step) * kNP + np) * 32);
  };
  uint4 b[kKC][kNP];
#pragma unroll
  for (int kc = 0; kc < kKC; ++kc) weights(kc, b[kc]);
  std::uint32_t part[kNT][2];
#pragma unroll
  for (auto& run : part) run[0] = run[1] = 0U;
  const auto add = [&](int f, int nt) {
    const float2 low = unpack_half2(part[nt][0]), high = unpack_half2(part[nt][1]);
    acc[f][nt].r[0] += low.x;
    acc[f][nt].r[1] += low.y;
    acc[f][nt].r[2] += high.x;
    acc[f][nt].r[3] += high.y;
    part[nt][0] = part[nt][1] = 0U;
  };
#pragma unroll 1
  for (int tap = 0; tap < Taps; ++tap) {
    const int dy = tap / 3, dx = tap - dy * 3;
#pragma unroll
    for (int f = 0; f < kMF; ++f) {
      const std::uint32_t at =
          base + static_cast<std::uint32_t>((((f >> 1) + dy) * kSW + 16 * (f & 1) + dx) * kLds * 2);
      std::uint32_t a[2][4];
      ldmatrix4(a[0], at);
#pragma unroll
      for (int kc = 0; kc < kKC; ++kc) {
        if (kc + 1 < kKC) ldmatrix4(a[(kc + 1) & 1], at + static_cast<std::uint32_t>((kc + 1) * 32));
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
          // The run before: of the fragment before, or of the last one a tap earlier.
          if (kc == 0) add((f + kMF - 1) % kMF, nt);
          const uint4 v = b[kc][nt / 2];
          mma_f16(part[nt], a[kc & 1], nt % 2 == 0 ? v.x : v.z, nt % 2 == 0 ? v.y : v.w);
        }
        if (f + 1 == kMF && tap + 1 < Taps) weights((tap + 1) * kKC + kc, b[kc]);
      }
    }
  }
#pragma unroll
  for (int nt = 0; nt < kNT; ++nt) add(kMF - 1, nt);
}

// The tile's NHWC output (Cout channels), from shared memory at stride Cout + 8, in whole rows.
template <int Cout, int Rows = kTH, bool Rolling = false>
__device__ __forceinline__ void store_nhwc(const __half* o, const Params& p, int ty0, int tx0) {
  constexpr int kChunks = Cout / 8, kLdo = Cout + 8;
  const int ld = p.out_ld != 0 ? p.out_ld : Cout, ye = row_end(p);
  for (int i = static_cast<int>(threadIdx.x); i < Rows * kTW * kChunks; i += kThreads) {
    const int q = i / kChunks, c = i - q * kChunks;
    const int y = ty0 + q / kTW, x = tx0 + q % kTW;
    if (y < p.y0 || y >= ye || x >= p.fw) continue;  // rows above the band are not this launch's
    const int row = Rolling ? y & p.output_row_mask : y;
    const long pixel = static_cast<long>(row) * p.fw + x;
    const uint4 v = *reinterpret_cast<const uint4*>(o + q * kLdo + c * 8);
    if (p.out != nullptr) *reinterpret_cast<uint4*>(p.out + pixel * ld + c * 8) = v;
  }
}

// to_pixel: the tile of 48 channels (stride 56) in DepthToSpace(4, CRD), channel 16c + 4bh + bw -> plane c,
// pixel (4y + bh, 4x + bw). NCHW FP16 output by 8 pixels (16 bytes), and the ring pixel by pixel.
__device__ __forceinline__ void store_pixel(const __half* o, const Params& p, int ty0, int tx0) {
  constexpr int kLdo = kPixel + 8, kRowsOut = 4 * kTH, kChunks = 4 * kTW / 8;
  const int ow = 4 * p.fw, oh = 4 * p.fh, ye = row_end(p);
  const long plane = static_cast<long>(oh) * ow;
  if (p.out != nullptr) {
    for (int i = static_cast<int>(threadIdx.x); i < 3 * kRowsOut * kChunks; i += kThreads) {
      const int c = i / (kRowsOut * kChunks), rest = i - c * kRowsOut * kChunks;
      const int ly = rest / kChunks, k = rest - ly * kChunks;
      const int y = ty0 + (ly >> 2), x = tx0 + 2 * k;
      if (y >= ye || x >= p.fw) continue;
      const int bh = ly & 3;
      const __half* row = o + ((ly >> 2) * kTW + 2 * k) * kLdo + 16 * c + 4 * bh;
      uint4 v;
      v.x = *reinterpret_cast<const std::uint32_t*>(row);
      v.z = *reinterpret_cast<const std::uint32_t*>(row + 2);
      v.y = *reinterpret_cast<const std::uint32_t*>(row + kLdo);
      v.w = *reinterpret_cast<const std::uint32_t*>(row + kLdo + 2);
      // Two 8-byte writes: an odd width does not keep the 16-byte alignment from one row to the next, and the
      // second pixel may leave the image.
      __half* at = p.out + c * plane + static_cast<long>(4 * y + bh) * ow + 4 * x;
      *reinterpret_cast<uint2*>(at) = make_uint2(v.x, v.z);
      if (x + 1 < p.fw) *reinterpret_cast<uint2*>(at + 4) = make_uint2(v.y, v.w);
    }
  }
  if (p.surface.object == 0) return;
  for (int i = static_cast<int>(threadIdx.x); i < kRowsOut * 4 * kTW; i += kThreads) {
    const int ly = i / (4 * kTW), lx = i - ly * 4 * kTW;
    const int ox = 4 * tx0 + lx, oy = 4 * ty0 + ly;
    if (ox >= p.surf_w || oy >= p.surf_h || ty0 + (ly >> 2) >= ye || tx0 + (lx >> 2) >= p.fw) continue;
    const __half* px = o + ((ly >> 2) * kTW + (lx >> 2)) * kLdo + 4 * (ly & 3) + (lx & 3);
    store_ring(p.surface, ox, oy, px[0], px[16], px[32]);
  }
}

// End of block: v (bias included) is in acc; o holds the tile's x (stride Cout + 8). The 1×1 reads v as
// operand A (two neighbouring n8 tiles of the accumulator make an m16k16 fragment); o receives the output.
// w1s: the packed 1×1, in shared memory (read by lds128: with __ldg, ptxas took its 64 registers out of the
// fragment loop, and the f32 variant spilled).
template <int C, Acc A, bool CacheV = false>
__device__ __forceinline__ void gate(const Frag<A> (&acc)[kMF][C / 8], __half* o, std::uint32_t w1s,
                                     const Params& p, int warp, int lane, bool& hit) {
  constexpr int kKC = C / 16, kNP = C / 16, kLdo = C + 8;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int f = 0; f < kMF; ++f) {
    // v = sum + bias, recomputed at the write rather than kept: fewer registers (no spill in f32).
    const auto value = [&](int nt, int h) {
      const float2 b = __ldg(reinterpret_cast<const float2*>(p.bias + nt * 8 + 2 * t));
      const float2 s = sums(acc[f][nt], h, hit);
      return make_float2(s.x + b.x, s.y + b.y);
    };
    std::uint32_t a[kKC][4];
    float2 cached[C / 8][2];
#pragma unroll
    for (int kc = 0; kc < kKC; ++kc) {
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float2 v = value(2 * kc + j, h);
          a[kc][2 * j + h] = pack_half2(v.x, v.y);
          if constexpr (CacheV) cached[2 * kc + j][h] = v;
        }
    }
    const int q0 = (warp * kRows + (f >> 1)) * kTW + 16 * (f & 1) + g;
#pragma unroll
    for (int np = 0; np < kNP; ++np) {
      Frag<A> d[2];
      d[0].clear();
      d[1].clear();
#pragma unroll
      for (int kc = 0; kc < kKC; ++kc) {
        const uint4 b = lds128(w1s + static_cast<std::uint32_t>(((kc * kNP + np) * 32 + lane) * 16));
        d[0].mma(a[kc], b.x, b.y);
        d[1].mma(a[kc], b.z, b.w);
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int nt = 2 * np + j, ch = nt * 8 + 2 * t;
        const float2 b1 = __ldg(reinterpret_cast<const float2*>(p.b1 + ch));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          __half2* at = reinterpret_cast<__half2*>(o + (q0 + 8 * h) * kLdo + ch);
          const float2 x = __half22float2(*at);
          const float2 dd = sums(d[j], h, hit), v = CacheV ? cached[nt][h] : value(nt, h);
          *at = to_half2((v.x + x.x) * tanh_approx(dd.x + b1.x), (v.y + x.y) * tanh_approx(dd.y + b1.y));
        }
      }
    }
  }
}

// Bias (+ Relu) from acc to o (stride Cout + 8).
template <int Cout, bool Relu, Acc A, bool PackedNoStatus = false>
__device__ __forceinline__ void plain(const Frag<A> (&acc)[kMF][Cout / 8], __half* o, const float* bias,
                                      int warp, int lane, bool& hit) {
  constexpr int kNT = Cout / 8, kLdo = Cout + 8;
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int f = 0; f < kMF; ++f) {
    const int q0 = (warp * kRows + (f >> 1)) * kTW + 16 * (f & 1) + g;
#pragma unroll
    for (int nt = 0; nt < kNT; ++nt) {
      const int ch = nt * 8 + 2 * t;
      const float2 b = __ldg(reinterpret_cast<const float2*>(bias + ch));
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float2 s = [&]() {
          if constexpr (PackedNoStatus)
            return packed_sums_no_status(acc[f][nt], h);
          else
            return sums(acc[f][nt], h, hit);
        }();
        float x0 = s.x + b.x, x1 = s.y + b.y;
        if constexpr (Relu) {
          x0 = fmaxf(x0, 0.F);
          x1 = fmaxf(x1, 0.F);
        }
        *reinterpret_cast<__half2*>(o + (q0 + 8 * h) * kLdo + ch) = to_half2(x0, x1);
      }
    }
  }
}

// FP16 weights [output][position][input] (the package) packed in the order of the B fragments of mma
// m16n8k16: k step (position, slice of 16 inputs), pair of n8 tiles, lane (g = lane / 4, t = lane % 4); 4
// words per lane: b0 and b1 of tile 2·np, then of tile 2·np + 1. b0 = inputs 2t and 2t + 1 of output 8·tile +
// g, b1 = inputs 2t + 8 and 2t + 9; the smallest input in the low half of the word.
inline std::vector<std::uint32_t> pack(const std::uint16_t* w, int cout, int taps, int cin) {
  const int kcs = cin / 16, nps = cout / 16, kss = taps * kcs;
  std::vector<std::uint32_t> out(static_cast<std::size_t>(kss) * nps * 32 * 4);
  const auto at = [&](int n, int tap, int ci) -> std::uint32_t {
    return w[(static_cast<std::size_t>(n) * taps + tap) * cin + ci];
  };
  for (int ks = 0; ks < kss; ++ks) {
    const int tap = ks / kcs, kc = ks % kcs;
    for (int np = 0; np < nps; ++np)
      for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2, t = lane & 3, k0 = kc * 16 + 2 * t;
        const std::size_t base = ((static_cast<std::size_t>(ks) * nps + np) * 32 + lane) * 4;
        for (int j = 0; j < 2; ++j) {
          const int n = (2 * np + j) * 8 + g;
          out[base + 2 * j] = at(n, tap, k0) | (at(n, tap, k0 + 1) << 16U);
          out[base + 2 * j + 1] = at(n, tap, k0 + 8) | (at(n, tap, k0 + 9) << 16U);
        }
      }
  }
  return out;
}

}  // namespace kirari::gpu::cuda::span_native

// --- Convolution ---

// The convolution of SPAN's native kernels (docs/engines.md): conv_kernel, on the helpers of
// nets/span/native.cuh, and its shared-weight loop (accumulate_shared).

namespace kirari::gpu::cuda::span_native {

// accumulate, shared weights: the weights of a k step (weight_stage_bytes) arrive once per block in shared
// memory (wbuf: two steps, the one being read and the one arriving) instead of once per warp from L2, where
// four warps read 74 KB per tile again at 64 channels; one barrier per step. The tile is stored according to
// Tile<Cin, true>. Same sums in the same order: output identical to the bit.
template <int Cin, int Cout, int Taps, Acc A>
__device__ __forceinline__ void accumulate_shared(Frag<A> (&acc)[kMF][Cout / 8], const __half* s,
                                                  const uint4* w, std::uint32_t wbuf, int ks0, int warp,
                                                  int lane) {
  using T = Tile<Cin, true>;
  constexpr int kHalo = Taps == 9 ? 1 : 0, kSW = kTW + 2 * kHalo;
  constexpr int kKC = Cin / 16, kNP = Cout / 16, kKS = Taps * kKC, kStage = kNP * 32;  // uint4 per step
  static_assert(kStage <= kThreads, "one uint4 of a step's weights per thread at most");
  const std::uint32_t tile = smem_u32(s);
  // Step ks of the weights to its place (ks % 2): one uint4 per thread.
  const bool stager = static_cast<int>(threadIdx.x) < kStage;
  const std::uint32_t to = wbuf + static_cast<std::uint32_t>(threadIdx.x) * 16;
  const uint4* from = w + static_cast<long>(ks0) * kStage + threadIdx.x;
  if (stager) cp_async16(to, from, true);
  // ldmatrix.x4: lane l gives row l % 16 of the fragment, half-K l / 16.
  const int row = warp * kRows * kSW + (lane & 15), half = lane >> 4;
#pragma unroll 1
  for (int tap = 0; tap < Taps; ++tap) {
    const int dy = tap / 3, dx = tap - dy * 3;
    int pixel[kMF];
#pragma unroll
    for (int f = 0; f < kMF; ++f) pixel[f] = row + ((f >> 1) + dy) * kSW + 16 * (f & 1) + dx;
#pragma unroll
    for (int kc = 0; kc < kKC; ++kc) {
      const int ks = tap * kKC + kc;
      cp_async_wait_all();
      __syncthreads();  // step ks is here; nobody reads step ks - 1 any more, its place is free
      if (stager && ks + 1 < kKS)
        cp_async16(to + static_cast<std::uint32_t>(((ks + 1) & 1) * kStage * 16), from + (ks + 1) * kStage,
                   true);
      uint4 b[kNP];
#pragma unroll
      for (int np = 0; np < kNP; ++np)
        b[np] = lds128(wbuf + static_cast<std::uint32_t>(((ks & 1) * kStage + np * 32 + lane) * 16));
      std::uint32_t a[kMF][4];
#pragma unroll
      for (int f = 0; f < kMF; ++f)
        ldmatrix4(a[f], tile + static_cast<std::uint32_t>(T::at(pixel[f], 2 * kc + half)));
#pragma unroll
      for (int f = 0; f < kMF; ++f)
#pragma unroll
        for (int np = 0; np < kNP; ++np) {
          if (kc == 0) acc[f][2 * np].end_run();
          acc[f][2 * np].mma(a[f], b[np].x, b[np].y);
          if (kc == 0) acc[f][2 * np + 1].end_run();
          acc[f][2 * np + 1].mma(a[f], b[np].z, b[np].w);
        }
    }
  }
#pragma unroll
  for (int f = 0; f < kMF; ++f)
#pragma unroll
    for (int nt = 0; nt < Cout / 8; ++nt) acc[f][nt].end_run();
}

// The products of one source, whose weights start at step first, by the function of the kernel's sums.
template <int Cin, int Cout, int Taps, Acc A, bool Shared, bool Compact, Acc Sum>
__device__ __forceinline__ void products(Frag<Sum> (&acc)[kMF][Cout / 8], const __half* s, const uint4* w,
                                         int first, int warp, int lane) {
  if constexpr (Shared) {
    constexpr int kHalo = Taps == 9 ? 1 : 0;
    constexpr int kTile = (kTH + 2 * kHalo) * (kTW + 2 * kHalo) * Tile<Cin, true>::kPitch * 16;
    accumulate_shared<Cin, Cout, Taps, A>(acc, s, w, smem_u32(s) + kTile, first, warp, lane);
  } else if constexpr (A == Acc::kRuns) {
    accumulate_runs<Cin, Cout, Taps>(acc, s, w + static_cast<long>(first) * (Cout / 16) * 32, warp, lane);
  } else {
    accumulate<Cin, Cout, Taps, A, Compact>(acc, s, w, first, warp, lane);
  }
}

template <int Cout, Acc A, bool CacheV = false, bool Rolling = false>
__device__ __forceinline__ void gate_tile(const Frag<A> (&acc)[kMF][Cout / 8], __half* s, const Params& p,
                                          int ty0, int tx0, int warp, int lane, bool& hit) {
  // The tile's x at stride Cout + 8, then the packed 1×1 (Cout² halves) right after.
  const std::uint32_t w1s = smem_u32(s) + static_cast<std::uint32_t>(kTH * kTW * (Cout + 8) * 2);
  load_nhwc<Cout, 0, false, kTH, Rolling>(s, p.skip, Cout, p.fh, p.fw, ty0, tx0, p.skip_row_mask);
  for (int i = static_cast<int>(threadIdx.x); i < Cout * Cout / 8; i += kThreads)
    cp_async16(w1s + static_cast<std::uint32_t>(i * 16), p.w1 + i, true);
  cp_async_wait_all();
  __syncthreads();
  gate<Cout, A, CacheV>(acc, s, w1s, p, warp, lane, hit);
}

// The end of a convolution, once the sums are in acc and shared memory is free: epilogue (gate or bias and
// Relu) to s, then the write.
template <int Cout, Mode M, bool Relu, Acc A, bool CacheV = false, bool Rolling = false,
          bool PackedNoStatus = false>
__device__ __forceinline__ void finish(const Frag<A> (&acc)[kMF][Cout / 8], __half* s, const Params& p,
                                       int ty0, int tx0, int warp, int lane) {
  bool hit = false;  // an overflowed f16 sum (sums)
  if constexpr (M == Mode::kGate) {
    gate_tile<Cout, A, CacheV, Rolling>(acc, s, p, ty0, tx0, warp, lane, hit);
  } else {
    if constexpr (PackedNoStatus) static_assert(A == Acc::kF16 && M == Mode::kPlain);
    plain<Cout, Relu, A, PackedNoStatus>(acc, s, p.bias, warp, lane, hit);
  }
  // Rare: several threads write the same value, without an atomic.
  if constexpr (A == Acc::kF16)
    if (hit && p.overflow != nullptr) *reinterpret_cast<volatile int*>(p.overflow) = 1;
  __syncthreads();
  if constexpr (M == Mode::kPixel)
    store_pixel(s, p, ty0, tx0);
  else
    store_nhwc<Cout, kTH, Rolling>(s, p, ty0, tx0);
}

template <int Cin, int Cout, int Taps, int Sources, Src From, Mode M, bool Shared>
inline constexpr bool kCompactDirect = Cin == 48 && Cout == 48 && Taps == 9 && Sources == 1 &&
                                       From == Src::kNhwc && M == Mode::kPlain && !Shared;

// A whole convolution. Sources: 1 (kImage, or one NHWC), or 4 (conv_cat, K = 4 · Cin). Shared: the shared
// weights (accumulate_shared), their two steps right after the tile.
template <int Cin, int Cout, int Taps, int Sources, Src From, Mode M, bool Relu, Acc A, bool Shared = false,
          bool CacheV = false, bool Rolling = false, bool Compact = false, bool PackedNoStatus = false>
__global__ void __launch_bounds__(kThreads) conv_kernel(Params p) {
  static_assert(Cin % 16 == 0 && Cout % 16 == 0, "channels by 16");
  static_assert(M != Mode::kGate || Cin == Cout, "the gate follows a square conv");
  static_assert(!Compact || kCompactDirect<Cin, Cout, Taps, Sources, From, M, Shared>);
  constexpr int kHalo = Taps == 9 ? 1 : 0;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto* s = reinterpret_cast<__half*>(smem_raw);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int first = Rolling && p.mask != nullptr ? p.y0 & ~(kTH - 1) : p.y0;
  const int ty0 = first + static_cast<int>(blockIdx.y) * kTH, tx0 = static_cast<int>(blockIdx.x) * kTW;
  if (p.mask != nullptr) {  // the whole block exits together, before the first barrier
    const unsigned tile_row = Rolling ? static_cast<unsigned>(ty0 / kTH) : blockIdx.y;
    const unsigned tile = tile_row * gridDim.x + blockIdx.x;
    if (((__ldg(p.mask + (tile >> 5U)) >> (tile & 31U)) & 1U) == 0U) return;
  }

  constexpr Acc kSum =
      A == Acc::kRuns && !Shared ? Acc::kF32 : A;  // accumulate_runs keeps the runs to itself
  Frag<kSum> acc[kMF][Cout / 8];
#pragma unroll
  for (int f = 0; f < kMF; ++f)
#pragma unroll
    for (int nt = 0; nt < Cout / 8; ++nt) acc[f][nt].clear();

#pragma unroll 1
  for (int src = 0; src < Sources; ++src) {
    if (src > 0) __syncthreads();  // the previous source is no longer read
    if constexpr (From == Src::kImage) {
      load_image(s, p.in[0], p.fh, p.fw, ty0, tx0);
    } else {
      // Not p.in[src]: an index unknown at compile time copies the parameter array onto the stack.
      const __half* from = src == 0 ? p.in[0] : src == 1 ? p.in[1] : src == 2 ? p.in[2] : p.in[3];
      int row_mask = -1;
      if constexpr (Rolling)
        row_mask = src == 0   ? p.input_row_mask[0]
                   : src == 1 ? p.input_row_mask[1]
                   : src == 2 ? p.input_row_mask[2]
                              : p.input_row_mask[3];
      load_nhwc<Cin, kHalo, Shared, kTH, Rolling, Compact, A == Acc::kRuns>(
          s, from, p.in_ld != 0 ? p.in_ld : Cin, p.fh, p.fw, ty0, tx0, row_mask, p.outside);
      cp_async_wait_all();
    }
    __syncthreads();
    products<Cin, Cout, Taps, A, Shared, Compact>(acc, s, p.w, src * Taps * (Cin / 16), warp, lane);
  }
  __syncthreads();  // the input tile is no longer read: shared memory receives the output
  finish<Cout, M, Relu, kSum, CacheV, Rolling, PackedNoStatus>(acc, s, p, ty0, tx0, warp, lane);
}

}  // namespace kirari::gpu::cuda::span_native

// --- Gate and concatenation ---

namespace kirari::gpu::cuda::span_native {

// First source of conv_cat. The four words of the A fragment are loaded in the same m16k16 order in which
// gate assembles them in registers. Shared memory keeps the gate's Half output.
template <int C>
__device__ __forceinline__ void cat_first_source(Frag<Acc::kF16> (&acc)[kMF][C / 8], const Params& cat,
                                                 int ty0, int tx0, int warp, int lane) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int kc = 0; kc < C / 16; ++kc) {
    uint4 weights[C / 16];
#pragma unroll
    for (int np = 0; np < C / 16; ++np) weights[np] = __ldg(cat.w + (kc * (C / 16) + np) * 32 + lane);
#pragma unroll
    for (int f = 0; f < kMF; ++f) {
      const int y = ty0 + warp * kRows + (f >> 1);
      const int x = tx0 + 16 * (f & 1) + g;
      const int ch = kc * 16 + 2 * t;
      std::uint32_t a[4] = {};
      // S0 is also cat's final output. The tile's reads precede the writes and stay on the ordinary global
      // loads, since the buffer is modified by the kernel.
      if (y < cat.fh && x < cat.fw) {
        const __half* p = cat.in[0] + (static_cast<long>(y) * cat.fw + x) * C + ch;
        a[0] = *reinterpret_cast<const std::uint32_t*>(p);
        a[2] = *reinterpret_cast<const std::uint32_t*>(p + 8);
      }
      if (y < cat.fh && x + 8 < cat.fw) {
        const __half* p = cat.in[0] + (static_cast<long>(y) * cat.fw + x + 8) * C + ch;
        a[1] = *reinterpret_cast<const std::uint32_t*>(p);
        a[3] = *reinterpret_cast<const std::uint32_t*>(p + 8);
      }
#pragma unroll
      for (int np = 0; np < C / 16; ++np) {
        acc[f][2 * np].mma(a, weights[np].x, weights[np].y);
        acc[f][2 * np + 1].mma(a, weights[np].z, weights[np].w);
      }
    }
  }
}

// Last 3×3 and gate, then the 1×1 conv_cat. The gate's output is its second source and does not leave shared
// memory. The rest of the computation is in conv_kernel's order.
template <int C, bool Shared = false>
__global__ void __launch_bounds__(kThreads) gate_cat_kernel(Params last, Params cat) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto* s = reinterpret_cast<__half*>(smem_raw);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int y = cat.y0 + static_cast<int>(blockIdx.y) * kTH, x = static_cast<int>(blockIdx.x) * kTW;
  {
    Frag<Acc::kF16> acc[kMF][C / 8];
#pragma unroll
    for (auto& row : acc)
#pragma unroll
      for (auto& fragment : row) fragment.clear();
    load_nhwc<C, 1, Shared>(s, last.in[0], C, last.fh, last.fw, y, x);
    cp_async_wait_all();
    __syncthreads();
    if constexpr (Shared) {
      constexpr int kTileBytes = (kTH + 2) * (kTW + 2) * Tile<C, true>::kPitch * 16;
      accumulate_shared<C, C, 9, Acc::kF16>(acc, s, last.w, smem_u32(s) + kTileBytes, 0, warp, lane);
    } else {
      accumulate<C, C, 9, Acc::kF16>(acc, s, last.w, 0, warp, lane);
    }
    __syncthreads();
    bool hit = false;
    gate_tile<C, Acc::kF16>(acc, s, last, y, x, warp, lane, hit);
  }
  __syncthreads();

  Frag<Acc::kF16> acc[kMF][C / 8];
#pragma unroll
  for (auto& row : acc)
#pragma unroll
    for (auto& fragment : row) fragment.clear();
  cat_first_source<C>(acc, cat, y, x, warp, lane);
  accumulate<C, C, 1, Acc::kF16>(acc, s, cat.w, C / 16, warp, lane);
  for (int i = 2; i < 4; ++i) {
    __syncthreads();
    const __half* from = i == 2 ? cat.in[2] : cat.in[3];
    load_nhwc<C, 0>(s, from, C, cat.fh, cat.fw, y, x);
    cp_async_wait_all();
    __syncthreads();
    accumulate<C, C, 1, Acc::kF16>(acc, s, cat.w, i * (C / 16), warp, lane);
  }
  __syncthreads();
  finish<C, Mode::kPlain, false, Acc::kF16>(acc, s, cat, y, x, warp, lane);
}

}  // namespace kirari::gpu::cuda::span_native

// --- Vertical concatenation ---

namespace kirari::gpu::cuda::span_native::vertical {

// The gate stays in shared memory. The other three slices are already in NHWC. The ordinary reads allow
// cat.in[0] and cat.out to refer to the same buffer.

template <int C>
__device__ __forceinline__ void gather_cat(std::uint32_t (&a)[4], const __half* in, const Params& cat, int x,
                                           int y, int ch) {
  const __half* row = in + static_cast<long>(y) * cat.fw * C + ch;
  if (x < cat.fw) {
    a[0] = *reinterpret_cast<const unsigned*>(row + x * C);
    a[2] = *reinterpret_cast<const unsigned*>(row + x * C + 8);
  }
  if (x + 8 < cat.fw) {
    a[1] = *reinterpret_cast<const unsigned*>(row + (x + 8) * C);
    a[3] = *reinterpret_cast<const unsigned*>(row + (x + 8) * C + 8);
  }
}

template <int C>
__device__ __forceinline__ void fused_cat(__half* s, const Params& cat, int x0, int y0, int warp, int lane) {
  constexpr int kKC = C / 16, kPitch = C + 8;
  const int g = lane >> 2, t = lane & 3, y = y0 + warp;
  constexpr int kWidth = 32;
  const auto saddr = smem_u32(s);
  const auto base = saddr + static_cast<unsigned>(((warp * kWidth + (lane & 15)) * kPitch + (lane >> 4) * 8) *
                                                  sizeof(__half));
  Frag<Acc::kF16> acc[2][C / 8];
#pragma unroll
  for (auto& row : acc)
#pragma unroll
    for (auto& frag : row) frag.clear();
  const auto multiply = [&](auto source_index) {
    constexpr int src = decltype(source_index)::value;
#pragma unroll
    for (int kc = 0; kc < kKC; ++kc) {
      std::uint32_t a[2][4]{};
#pragma unroll
      for (int f = 0; f < 2; ++f) {
        if constexpr (src == 1) {
          ldmatrix4(a[f], base + static_cast<unsigned>((f * 16 * kPitch + kc * 16) * sizeof(__half)));
        } else if (y >= cat.y0 && y < row_end(cat)) {
          gather_cat<C>(a[f], cat.in[src], cat, x0 + f * 16 + g, y, kc * 16 + t * 2);
        }
      }
#pragma unroll
      for (int np = 0; np < kKC; ++np) {
        const uint4 w = __ldg(cat.w + ((((src * kKC + kc) * kKC) + np) * 32 + lane));
#pragma unroll
        for (int f = 0; f < 2; ++f) {
          acc[f][2 * np].mma(a[f], w.x, w.y);
          acc[f][2 * np + 1].mma(a[f], w.z, w.w);
        }
      }
    }
  };
  multiply(std::integral_constant<int, 0>{});
  multiply(std::integral_constant<int, 1>{});
  multiply(std::integral_constant<int, 2>{});
  multiply(std::integral_constant<int, 3>{});
  __syncwarp();
#pragma unroll
  for (int n = 0; n < C / 8; ++n) {
    const int ch = n * 8 + t * 2;
    const auto bias = __ldg(reinterpret_cast<const float2*>(cat.bias + ch));
#pragma unroll
    for (int f = 0; f < 2; ++f)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        bool hit = false;
        const auto v = sums(acc[f][n], h, hit);
        const int x = f * 16 + g + h * 8;
        *reinterpret_cast<__half2*>(s + (warp * kWidth + x) * kPitch + ch) =
            to_half2(v.x + bias.x, v.y + bias.y);
      }
  }
}

}  // namespace kirari::gpu::cuda::span_native::vertical
