// The kernels of DistilDRBA v2 lite's last block on CUDA (tail.cu, DrbaTailNative in net.h): the transposed
// projection and the hot path fed by the X2 glue. Reference: the last block of the
// DistilDRBA ONNX graph, checked against the Vulkan engine by tests/unit/backend_cuda/drba_fused_test.cpp.
// Sections: Tail projection; Tail hot path.
#pragma once

#include "gpu/nvidia/nets/drba/kernels.h"
#include "gpu/nvidia/nets/drba/sampling.cuh"
#include "gpu/nvidia/nets/rife/plan.h"

// --- Tail projection ---

namespace kirari::gpu::cuda::drba_tail_projection {
namespace cn = conv_native;
using Sum = cn::Frag<cn::Acc::kF32>;
constexpr int kChannels = 96, kChunk = 16, kChunks = kChannels / kChunk;
constexpr int kOutputPitch = 24, kBiasPitch = 32, kSharedPitch = kChunk + 8;
constexpr int kWidth = 16, kRows = 2;

namespace {

// A CTA projects two horizontal parities and shares their central tap.
struct Tile {
  static constexpr int height = kRows * cn::kWarps;
  static constexpr int input_height = height + 1;
  static constexpr int input_width = kWidth + 2;
  static constexpr int bytes = input_height * input_width * kSharedPitch * sizeof(__half);
};

struct Weight {
  uint4 lo;
  uint2 hi;
};

__device__ __forceinline__ Weight load_weight(const uint4* packed, int tap, int chunk) {
  const auto* v = packed + (tap * kChunks + chunk) * 64;
  return {__ldg(v), __ldg(reinterpret_cast<const uint2*>(v + 32))};
}

__device__ __forceinline__ void dot(Sum (&sum)[3], const std::uint32_t (&values)[4], const Weight& w) {
  sum[0].mma(values, w.lo.x, w.lo.y);
  sum[1].mma(values, w.lo.z, w.lo.w);
  sum[2].mma(values, w.hi.x, w.hi.y);
}

__device__ __forceinline__ void emit(const Sum (&sum)[2][kRows][3], const cn::Params& p, int tx, int ty,
                                     int py, int warp, int lane) {
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int f = 0; f < kRows; ++f) {
    const int y = ty + warp * kRows + f, origin = tx + g;
    if (y >= p.oh) continue;
#pragma unroll
    for (int n = 0; n < 3; ++n) {
      const int channel = n * 8 + 2 * t;
      const auto even_bias = __ldg(reinterpret_cast<const float2*>(p.bias + (2 * py) * kBiasPitch + channel));
      const auto odd_bias =
          __ldg(reinterpret_cast<const float2*>(p.bias + (2 * py + 1) * kBiasPitch + channel));
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int x = origin + 8 * h;
        if (x >= p.ow) continue;
        const auto out = (static_cast<long>(2 * y + py) * (2 * p.ow) + 2 * x) * kOutputPitch + channel;
        const auto even = sum[0][f][n].pair(h);
        const auto odd = sum[1][f][n].pair(h);
        *reinterpret_cast<__half2*>(p.out + out) = cn::to_half2(even.x + even_bias.x, even.y + even_bias.y);
        *reinterpret_cast<__half2*>(p.out + out + kOutputPitch) =
            cn::to_half2(odd.x + odd_bias.x, odd.y + odd_bias.y);
      }
    }
  }
}

// The weights stay at stride CT32. The three useful groups compute the twenty planes and the four padding
// zeros. Each phase keeps the K16-then-tap order of the reference transposed kernel.
__global__ void __launch_bounds__(cn::kThreads, 2) project(cn::Params p) {
  extern __shared__ __align__(16) unsigned char raw[];
  auto* tile = reinterpret_cast<__half*>(raw);
  const int tx = static_cast<int>(blockIdx.x) * kWidth, ty = static_cast<int>(blockIdx.y) * Tile::height;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  const int py = static_cast<int>(blockIdx.z);
  constexpr int phase_stride = 4 * kChunks * 64;
  const auto* even = p.w + 2 * py * phase_stride + lane;
  const auto* odd = even + phase_stride;
  const auto base =
      cn::smem_u32(tile) + static_cast<std::uint32_t>(((lane & 15) * kSharedPitch + (lane >> 4) * 8) * 2);
  Sum sum[2][kRows][3];
#pragma unroll
  for (auto& phase : sum)
#pragma unroll
    for (auto& fragment : phase)
#pragma unroll
      for (auto& value : fragment) value.clear();

#pragma unroll 1
  for (int q = 0; q < kChunks; ++q) {
    if (q != 0) __syncthreads();
    cn::load_nhwc<kChunk, 1, Tile::input_height, Tile::input_width, false>(tile, p, q * kChunk, ty + py - 1,
                                                                           tx - 1);
    cn::cp_async_wait_all();
    __syncthreads();
#pragma unroll 1
    for (int dy = 0; dy < 2; ++dy) {
      const int tap = dy * 2;
      const auto e0 = load_weight(even, tap, q);
      const auto e1 = load_weight(even, tap + 1, q);
      const auto o0 = load_weight(odd, tap, q);
      const auto o1 = load_weight(odd, tap + 1, q);
#pragma unroll
      for (int f = 0; f < kRows; ++f) {
        const int y = warp * kRows + f + dy;
        const auto addr = base + static_cast<std::uint32_t>(y * Tile::input_width * kSharedPitch * 2);
        std::uint32_t middle[4], side[4];
        cn::ldmatrix4(side, addr);
        dot(sum[0][f], side, e0);
        cn::ldmatrix4(middle, addr + kSharedPitch * 2);
        dot(sum[0][f], middle, e1);
        dot(sum[1][f], middle, o0);
        cn::ldmatrix4(side, addr + 2 * kSharedPitch * 2);
        dot(sum[1][f], side, o1);
      }
    }
  }
  emit(sum, p, tx, ty, py, warp, lane);
}

}  // namespace

inline void launch(const cn::Params& p, cudaStream_t stream) {
  const dim3 grid((p.ow + kWidth - 1) / kWidth, (p.oh + Tile::height - 1) / Tile::height, 2);
  project<<<grid, cn::kThreads, Tile::bytes, stream>>>(p);
}
}  // namespace kirari::gpu::cuda::drba_tail_projection

// --- Tail hot path ---

// The X2 glue supplies the four moving slices to the last block's first Conv, on the measurement card at
// 1920 × 1088 only (DrbaFusedEngine::dedicated): a narrow tile of 16 output columns, each pixel's two K8
// half-fragments swapped by bit 2 of the pixel (vector_xor), its two flows kept as compact taps.

namespace kirari::gpu::cuda::drba_hot {
namespace {

namespace cn = conv_native;
using drba_sample::before_side;
using drba_sample::enlarge;
using drba_sample::sample;
using drba_sample::SourceZ;
using drba_sample::Tap;
using drba_sample::tap_of;
constexpr int kKc = 16, kCt = 48, kRows = 1, kS = 2, kKh = 3;
constexpr int kNarrowWidth = 16;
constexpr int kInputWidth = 480, kInputHeight = 272;

struct GlueTile {
  static constexpr int kTH = cn::kWarps * kRows;
  static constexpr int kIR = (kTH - 1) * kS + kKh;
  static constexpr int kIC = (kNarrowWidth - 1) * kS + kKh;
  static constexpr int kEven = (kIC + 1) / 2;
  static constexpr int kCells = kIR * kIC;
};
constexpr int kInputPitch = kKc;

struct CompactTap {
  unsigned anchor;
  float wx, wy;
};
static_assert(sizeof(CompactTap) == 12);
constexpr int kFusedSmem = GlueTile::kCells * (kInputPitch * sizeof(__half) + 2 * sizeof(CompactTap));

__device__ __forceinline__ CompactTap pack_tap(const Tap& t) {
  const unsigned next_x = t.i01 != t.i00, next_y = t.i10 != t.i00;
  return {static_cast<unsigned>(t.i00) | (next_x << 30U) | (next_y << 31U), t.wx, t.wy};
}

__device__ __forceinline__ Tap unpack_tap(const CompactTap& packed, int width) {
  const int base = static_cast<int>(packed.anchor & ((1U << 30U) - 1U));
  const int dx = static_cast<int>((packed.anchor >> 30U) & 1U);
  const int dy = static_cast<int>(packed.anchor >> 31U) * width;
  return {base, base + dx, base + dy, base + dx + dy, packed.wx, packed.wy};
}

// Each sequence of eight pixels reaches eight distinct vector banks. The two K8 half-fragments are swapped
// when bit 2 of the pixel changes.
__host__ __device__ constexpr int vector_xor(int pixel, int half) {
  return half ^ ((pixel >> 2) & 1);
}

__device__ __forceinline__ void store_vectors(__half* tile, int pixel, uint4 a, uint4 b) {
  auto* out = reinterpret_cast<uint4*>(tile + pixel * kInputPitch);
  out[vector_xor(pixel, 0)] = a;
  out[vector_xor(pixel, 1)] = b;
}

__device__ __forceinline__ bool present(const DrbaGlueParams& g, int x, int y) {
  return x >= 0 && y >= 0 && x < g.width && y < g.height;
}

__device__ __forceinline__ unsigned half_pair(__half a, __half b) {
  return static_cast<unsigned>(__half_as_ushort(a)) | (static_cast<unsigned>(__half_as_ushort(b)) << 16U);
}

// The two flows of each pixel, doubled and rounded to FP16 like the graph's, as taps into X2.
__device__ __forceinline__ void set_flows(CompactTap* flows, const DrbaGlueParams& g, int tx, int ty,
                                          int tid) {
  constexpr int kCells = GlueTile::kCells;
  const SourceZ z{static_cast<const __half*>(g.y), g.height / 2, g.width / 2};
  for (int i = tid; i < kCells; i += cn::kThreads) {
    const int x = tx + i % GlueTile::kIC, y = ty + i / GlueTile::kIC;
    if (!present(g, x, y)) continue;
    float r[4];
    enlarge<4>(z, 0, 2, x, y, r);
    const auto flow = [&r](int c) { return __half2float(__float2half_rn(r[c] * 2.F)); };
    flows[i] = pack_tap(tap_of(x, y, flow(0), flow(1), g.width, g.height));
    flows[kCells + i] = pack_tap(tap_of(x, y, flow(2), flow(3), g.width, g.height));
  }
}

struct Pixel {
  const __half* x;
  Tap middle, side;
  int area, at, side_image, side_encoding;
  __half time;

  template <int C>
  __device__ __forceinline__ __half channel() const {
    if constexpr (C <= 56) return x[C * area + at];
    if constexpr (C <= 59) return __float2half_rn(sample(x + (3 + C - 57) * area, middle));
    if constexpr (C <= 62) return __float2half_rn(sample(x + (side_image + C - 60) * area, side));
    if constexpr (C <= 78) return __float2half_rn(sample(x + (25 + C - 63) * area, middle));
    if constexpr (C <= 94) return __float2half_rn(sample(x + (side_encoding + C - 79) * area, side));
    return time;
  }
};

template <int Q, int I>
__device__ __forceinline__ uint4 pack_quad(const Pixel& p) {
  constexpr int base = 16 * Q + I * 8;
  return {half_pair(p.channel<base>(), p.channel<base + 1>()),
          half_pair(p.channel<base + 2>(), p.channel<base + 3>()),
          half_pair(p.channel<base + 4>(), p.channel<base + 5>()),
          half_pair(p.channel<base + 6>(), p.channel<base + 7>())};
}

template <int Q>
__device__ __forceinline__ void set_dynamic(__half* tile, const CompactTap* flows, const DrbaGlueParams& g,
                                            int tx, int ty, int tid, float tau, bool before) {
  constexpr int kCells = GlueTile::kCells;
  static_assert(Q >= 3 && Q <= 5);
  const int area = g.width * g.height;
  const auto* src = static_cast<const __half*>(g.x);
  for (int i = tid; i < kCells; i += cn::kThreads) {
    const int col = i % GlueTile::kIC, row = i / GlueTile::kIC;
    const int x = tx + col, y = ty + row;
    uint4 a{}, b{};
    if (present(g, x, y)) {
      const int at = y * g.width + x;
      const __half time = g.scalar_time ? __float2half_rn(tau) : src[(g.compact_time ? 57 : 95) * area + at];
      const Pixel p{src,
                    unpack_tap(flows[i], g.width),
                    unpack_tap(flows[kCells + i], g.width),
                    area,
                    at,
                    before ? 0 : 6,
                    before ? 9 : 41,
                    time};
      a = pack_quad<Q, 0>(p);
      b = pack_quad<Q, 1>(p);
    }
    store_vectors(tile, row * GlueTile::kIC + cn::smem_col<kS, GlueTile::kIC>(col), a, b);
  }
}

__device__ __forceinline__ void set_controls(__half* tile, const DrbaGlueParams& g, int tx, int ty, int tid) {
  constexpr int kCells = GlueTile::kCells;
  const SourceZ z{static_cast<const __half*>(g.y), g.height / 2, g.width / 2};
  for (int i = tid; i < kCells; i += cn::kThreads) {
    const int col = i % GlueTile::kIC, row = i / GlueTile::kIC;
    const int x = tx + col, y = ty + row;
    uint4 a{}, b{};
    if (present(g, x, y)) {
      float r[13];
      enlarge<13>(z, 0, 2, x, y, r);
      a = {half_pair(__float2half_rn(r[4]), __float2half_rn(r[5])),
           half_pair(__float2half_rn(r[6]), __float2half_rn(r[7])),
           half_pair(__float2half_rn(r[8]), __float2half_rn(r[9])),
           half_pair(__float2half_rn(r[10]), __float2half_rn(r[11]))};
      b = {half_pair(__float2half_rn(r[12]), __float2half_rn(r[0] * 2.F)),
           half_pair(__float2half_rn(r[1] * 2.F), __float2half_rn(r[2] * 2.F)),
           half_pair(__float2half_rn(r[3] * 2.F), __ushort_as_half(0)), 0U};
    }
    store_vectors(tile, row * GlueTile::kIC + cn::smem_col<kS, GlueTile::kIC>(col), a, b);
  }
}

template <bool Prefetch>
__device__ __forceinline__ void accumulate_xor(cn::Frag<cn::Acc::kF32> (&acc)[6], const __half* tile,
                                               const uint4* w, int q, int warp, int lane) {
  constexpr int groups = kCt / 16, chunks = 7;
  const std::uint32_t base = cn::smem_u32(tile);
  const auto* wl = w + lane;
  const auto fetch = [&](uint4(&b)[groups], int tap) {
    const int ks = tap * chunks + q;
#pragma unroll
    for (int n = 0; n < groups; ++n) b[n] = __ldg(wl + (ks * groups + n) * 32);
  };
  uint4 b[groups];
  if constexpr (Prefetch) fetch(b, 0);
#pragma unroll 1
  for (int tap = 0; tap < 9; ++tap) {
    uint4 next[groups];
    if constexpr (Prefetch) {
      if (tap < 8) fetch(next, tap + 1);
    } else {
      fetch(b, tap);
    }
    const int dy = tap / 3, dx = tap % 3;
    const int col0 = dx == 1 ? GlueTile::kEven : dx / 2;
    std::uint32_t a[4];
    const int pixel = (2 * warp + dy) * GlueTile::kIC + col0 + (lane & 15);
    const int half = vector_xor(pixel, lane >> 4);
    cn::ldmatrix4(a, base + static_cast<std::uint32_t>((pixel * kInputPitch + half * 8) * 2));
#pragma unroll
    for (int n = 0; n < groups; ++n) {
      acc[2 * n].mma(a, b[n].x, b[n].y);
      acc[2 * n + 1].mma(a, b[n].z, b[n].w);
    }
    if (Prefetch && tap < 8)
#pragma unroll
      for (int n = 0; n < groups; ++n) b[n] = next[n];
  }
}

// The planes cover an even width and x0 is even. Loading the pixels in pairs leaves only the odd left border
// to read separately.
__device__ __forceinline__ void load_x2_planes(__half* tile, const __half* source, int width, int height,
                                               int q, int x0, int y0) {
  constexpr int pairs = (GlueTile::kIC - 1) / 2;
  const int tid = static_cast<int>(threadIdx.x), area = width * height;
  const auto dst = [tile](int r, int col, int c) -> __half& {
    const int pixel = r * GlueTile::kIC + col;
    return tile[pixel * kInputPitch + vector_xor(pixel, c / 8) * 8 + c % 8];
  };
  for (int i = tid; i < kKc * GlueTile::kIR * pairs; i += cn::kThreads) {
    const int c = i / (GlueTile::kIR * pairs), r = (i / pairs) % GlueTile::kIR, col = i % pairs;
    const int x = x0 + 2 * col, y = y0 + r;
    const bool valid = y >= 0 && y < height && x < width;
    const auto* at = valid ? source + (q * kKc + c) * area + y * width + x : source;
    const __half2 pair = valid ? __ldg(reinterpret_cast<const __half2*>(at)) : __floats2half2_rn(0.F, 0.F);
    dst(r, GlueTile::kEven + col, c) = __low2half(pair);
    dst(r, col + 1, c) = __high2half(pair);
  }
  for (int i = tid; i < kKc * GlueTile::kIR; i += cn::kThreads) {
    const int c = i % kKc, r = i / kKc, x = x0 - 1, y = y0 + r;
    const bool valid = y >= 0 && y < height && x >= 0 && x < width;
    dst(r, 0, c) = valid ? __ldg(source + (q * kKc + c) * area + y * width + x) : __ushort_as_half(0);
  }
}

__device__ __forceinline__ void store_narrow(const cn::Frag<cn::Acc::kF32> (&acc)[6], __half* tile,
                                             cn::Params p, int ty, int tx, int warp, int lane, int tid) {
  constexpr int pitch = kCt + 8;
#pragma unroll
  for (int n = 0; n < 6; ++n) {
    const int c = 8 * n + 2 * (lane & 3);
    const auto bias = __ldg(reinterpret_cast<const float2*>(p.bias + c));
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int x = (lane >> 2) + 8 * m;
      const auto a = acc[n].pair(m);
      *reinterpret_cast<__half2*>(tile + (warp * kNarrowWidth + x) * pitch + c) =
          cn::to_half2(a.x + bias.x, a.y + bias.y);
    }
  }
  __syncthreads();
  for (int i = tid; i < GlueTile::kTH * kNarrowWidth * 6; i += cn::kThreads) {
    const int q = i / 6, c = (i % 6) * 8;
    const int y = ty + q / kNarrowWidth, x = tx + q % kNarrowWidth;
    if (x >= p.ow || y >= p.oh) continue;
    const long pixel = static_cast<long>(y) * p.ow + x;
    const auto v = *reinterpret_cast<const uint4*>(tile + q * pitch + c);
    *reinterpret_cast<uint4*>(p.out + pixel * p.out_ld + c) = cn::finish8(v, p, pixel, c);
  }
}

// Cold: the three fixed chunks are summed and their fragments saved in cache; otherwise they are read back
// from it, the same MMA sequence, so the same bits.
template <bool Cold>
__global__ void __launch_bounds__(cn::kThreads, 4) conv_glue(cn::Params p, DrbaGlueParams g, float4* cache) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 890
  // This fusion is selected only with the native Ada fine block.
  __trap();
#else
  constexpr int kCells = GlueTile::kCells;
  g.height = p.ih = kInputHeight;
  g.width = p.iw = kInputWidth;
  g.full_width = 4 * kInputWidth;
  g.full_height = 4 * kInputHeight;
  p.oh = kInputHeight / 2;
  p.ow = kInputWidth / 2;
  p.out_ld = kCt;
  extern __shared__ __align__(16) unsigned char raw[];
  auto* const tile = reinterpret_cast<__half*>(raw);
  auto* const flows = reinterpret_cast<CompactTap*>(tile + kCells * kInputPitch);
  const int tid = static_cast<int>(threadIdx.x), warp = tid / 32, lane = tid & 31;
  const int ty = static_cast<int>(blockIdx.y) * GlueTile::kTH;
  const int tx = static_cast<int>(blockIdx.x) * kNarrowWidth;
  const int left = tx * kS - 1, top = ty * kS - 1;
  // A half-tile exactly fills its fragment of the history cache.
  constexpr int stock_width = (kInputWidth / 2 + cn::kTW - 1) / cn::kTW;
  const auto block = static_cast<std::size_t>(blockIdx.y) * stock_width + blockIdx.x / 2;
  auto* const partial = cache + tid + (12 * block + 6 * (blockIdx.x % 2)) * cn::kThreads;
  constexpr int kChunks = 7;
  cn::Frag<cn::Acc::kF32> acc[6];
#pragma unroll
  for (int n = 0; n < 6; ++n) {
    if constexpr (Cold) {
      acc[n].clear();
    } else {
      const auto a = __ldg(partial + n * cn::kThreads);
      acc[n].r[0] = a.x;
      acc[n].r[1] = a.y;
      acc[n].r[2] = a.z;
      acc[n].r[3] = a.w;
    }
  }
  if constexpr (Cold) {
#pragma unroll 1
    for (int q = 0; q < 3; ++q) {
      load_x2_planes(tile, static_cast<const __half*>(g.x), g.width, g.height, q, left + 1, top);
      __syncthreads();
      // The first part has fewer registers because it writes the cache.
      accumulate_xor<false>(acc, tile, p.w, q, warp, lane);
      __syncthreads();
    }
#pragma unroll
    for (int n = 0; n < 6; ++n) {
      const auto& a = acc[n].r;
      partial[n * cn::kThreads] = make_float4(a[0], a[1], a[2], a[3]);
    }
  }
  set_flows(flows, g, left, top, tid);
  __syncthreads();

  const auto full_area = static_cast<std::size_t>(g.full_width) * g.full_height;
  const float tau = 2.F * __half2float(static_cast<const __half*>(g.pair01)[6U * full_area]);
  const bool before = before_side(tau);
#pragma unroll 1
  for (int q = 3; q < kChunks; ++q) {
    if (q != 3) __syncthreads();
    switch (q) {
      case 3:
        set_dynamic<3>(tile, flows, g, left, top, tid, tau, before);
        break;
      case 4:
        set_dynamic<4>(tile, flows, g, left, top, tid, tau, before);
        break;
      case 5:
        set_dynamic<5>(tile, flows, g, left, top, tid, tau, before);
        break;
      default:
        set_controls(tile, g, left, top, tid);
    }
    __syncthreads();
    accumulate_xor<true>(acc, tile, p.w, q, warp, lane);
  }
  __syncthreads();
  store_narrow(acc, tile, p, ty, tx, warp, lane, tid);
#endif
}
}  // namespace
}  // namespace kirari::gpu::cuda::drba_hot
