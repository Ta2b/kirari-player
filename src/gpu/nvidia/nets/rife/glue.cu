// The first convolution of a block of the native RIFE with its input computed on the fly (nets/rife/plan.h,
// pick_glue): the relay layout that gathers the flow and the attributes of the previous blocks, then the glue
// kernels at full resolution (D1) and at half (D2). Same roundings and same order of the sums as fused_glue
// followed by conv_kernel (nets/rife/fused.cuh, kernels/conv/conv.cuh).
// Sections: Glue relay; Native glue.
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/nets/rife/fused.cuh"
#include "gpu/nvidia/nets/rife/plan.h"

namespace kirari::gpu::cuda::rife_native {

// The scale of flow j among the K earlier blocks of the block at reduction D (1: the last one, 2: the one
// before), in RIFE's two splits: 8 8 4 2 1 (4.25) and 8 4 2 1 (4.22 lite).
template <int K, int D>
__host__ __device__ constexpr int split_scale(int j) {
  constexpr int kLast = K + D - 1;  // the rank of the block at full resolution
  static_assert(kLast == 3 || kLast == 4);
  return j < kLast - 3 ? 8 : 1 << (kLast - j);
}

}  // namespace kirari::gpu::cuda::rife_native

// --- Glue relay ---

namespace kirari::gpu::cuda::rife_native::relay {
// CRD layout to read the flow's four components, or the eight attributes, with a single shared load per
// neighbour. The transposition changes no FP16 code.
struct RelayCrd {
  const uint2* flow;
  const uint4* features;
  const __half* mask;
  int row0, col0, cols;

  __device__ __forceinline__ int index(int y, int x) const {
    return 4 * (((y >> 1) - row0) * cols + ((x >> 1) - col0)) + 2 * (y & 1) + (x & 1);
  }
};

template <int Parity>
__device__ __forceinline__ std::uint32_t relay_pair(uint2 a, uint2 b) {
  return __byte_perm(Parity < 2 ? a.x : a.y, Parity < 2 ? b.x : b.y, (Parity & 1) == 0 ? 0x5410 : 0x7632);
}

template <int Parity>
__device__ __forceinline__ void relay_scatter(uint2* flow, uint4* features, __half* mask, int cell,
                                              const uint2* from, bool last) {
  const int at = 4 * cell + Parity;
  flow[at] = make_uint2(relay_pair<Parity>(from[0], from[1]), relay_pair<Parity>(from[2], from[3]));
  if (last) {
    mask[at] = __ushort_as_half(
        static_cast<unsigned short>((Parity < 2 ? from[4].x : from[4].y) >> ((Parity & 1) * 16)));
    features[at] = make_uint4(relay_pair<Parity>(from[5], from[6]), relay_pair<Parity>(from[7], from[8]),
                              relay_pair<Parity>(from[9], from[10]), relay_pair<Parity>(from[11], from[12]));
  }
}

__device__ __forceinline__ RelayCrd stage_relay_crd(const FusedFlowSource& f, bool last, warp::Span px,
                                                    warp::Span py, __half* to, int scale) {
  const float inv = 1.F / static_cast<float>(scale);
  const warp::Span rx = warp::coarse_span(px.lo, px.hi, inv, 2 * f.width);
  const warp::Span ry = warp::coarse_span(py.lo, py.hi, inv, 2 * f.height);
  const int row0 = ry.lo / 2, col0 = rx.lo / 2, rows = ry.hi / 2 - row0 + 1, cols = rx.hi / 2 - col0 + 1;
  const int cells = rows * cols;
  auto* flow = reinterpret_cast<uint2*>(to);
  auto* features = last ? reinterpret_cast<uint4*>(to + 16 * cells) : nullptr;
  auto* mask = last ? to + 48 * cells : nullptr;
  const auto* y = static_cast<const __half*>(f.y);
  for (int cell = static_cast<int>(threadIdx.x); cell < cells; cell += kThreads) {
    const int row = row0 + cell / cols, col = col0 + cell % cols;
    const auto* from = reinterpret_cast<const uint2*>(y + (static_cast<long>(row) * f.width + col) * f.pitch);
    uint2 load[13];
#pragma unroll
    for (int c = 0; c < 4; ++c) load[c] = __ldg(from + c);
    if (last) {
#pragma unroll
      for (int c = 4; c < 13; ++c) load[c] = __ldg(from + c);
    }
    relay_scatter<0>(flow, features, mask, cell, load, last);
    relay_scatter<1>(flow, features, mask, cell, load, last);
    relay_scatter<2>(flow, features, mask, cell, load, last);
    relay_scatter<3>(flow, features, mask, cell, load, last);
  }
  return {flow, features, mask, row0, col0, cols};
}

struct FlowQuad {
  int a, b, d, e;
};

__device__ __forceinline__ FlowQuad relay_quad(const RelayCrd& r, const warp::Axis& x, const warp::Axis& y) {
  return {r.index(y.i0, x.i0), r.index(y.i0, x.i1), r.index(y.i1, x.i0), r.index(y.i1, x.i1)};
}

__device__ __forceinline__ float2 relay_resize(std::uint32_t a, std::uint32_t b, std::uint32_t d,
                                               std::uint32_t e, const warp::Axis& x, const warp::Axis& y) {
  const float2 aa = unpack_half2(a), bb = unpack_half2(b), dd = unpack_half2(d), ee = unpack_half2(e);
  return {warp::rounded(warp::lerp2(aa.x, bb.x, dd.x, ee.x, x, y)),
          warp::rounded(warp::lerp2(aa.y, bb.y, dd.y, ee.y, x, y))};
}

// The accumulated flow at point (x, y), as glue::flow_at, with the scales known at compile time.
template <int K>
__device__ __forceinline__ void flow_sample(const FusedGlueParams& g, const RelayCrd (&src)[K], int x, int y,
                                            float (&f)[4], warp::Axis& ax, warp::Axis& ay) {
#pragma unroll
  for (int j = 0; j < K; ++j) {
    const auto& source = g.source[j];
    const auto scale = static_cast<float>(split_scale<K, 1>(j));
    ax = warp::coarse_axis(x, 1.F / scale, 2 * source.width);
    ay = warp::coarse_axis(y, 1.F / scale, 2 * source.height);
    const auto q = relay_quad(src[j], ax, ay);
    const auto* flow = src[j].flow;
    const uint2 a = flow[q.a], b = flow[q.b], d = flow[q.d], e = flow[q.e];
    const auto low = relay_resize(a.x, b.x, d.x, e.x, ax, ay);
    const auto high = relay_resize(a.y, b.y, d.y, e.y, ax, ay);
    const float v[4]{low.x, low.y, high.x, high.y};
#pragma unroll
    for (int c = 0; c < 4; ++c) f[c] = j == 0 ? v[c] * scale : warp::rounded(f[c] + v[c] * scale);
  }
}

__device__ __forceinline__ float relay_mask(const RelayCrd& src, const warp::Axis& x, const warp::Axis& y) {
  const auto q = relay_quad(src, x, y);
  const auto* mask = src.mask;
  return warp::rounded(warp::lerp2(__half2float(mask[q.a]), __half2float(mask[q.b]), __half2float(mask[q.d]),
                                   __half2float(mask[q.e]), x, y));
}

__device__ __forceinline__ void relay_attributes(const RelayCrd& src, const warp::Axis& x,
                                                 const warp::Axis& y, float (&v)[16]) {
  const auto q = relay_quad(src, x, y);
  const auto* features = src.features;
  const uint4 a = features[q.a], b = features[q.b], d = features[q.d], e = features[q.e];
  const float2 p0 = relay_resize(a.x, b.x, d.x, e.x, x, y), p1 = relay_resize(a.y, b.y, d.y, e.y, x, y);
  const float2 p2 = relay_resize(a.z, b.z, d.z, e.z, x, y), p3 = relay_resize(a.w, b.w, d.w, e.w, x, y);
  v[0] = p0.x;
  v[1] = p0.y;
  v[2] = p1.x;
  v[3] = p1.y;
  v[4] = p2.x;
  v[5] = p2.y;
  v[6] = p3.x;
  v[7] = p3.y;
}

}  // namespace kirari::gpu::cuda::rife_native::relay

// --- Native glue ---

// The first convolution of a block of the native RIFE, input computed on the fly (nets/rife/plan.h,
// pick_glue): the last block at full resolution (D1), or the one before at half (D2, each point of X the mean
// of four full-resolution points, like fused_glue). At full resolution, the last block's X weighs 64 bytes
// per pixel (134 MB at 1920 × 1088), 33 MB at half: the glue used to write it, the convolution read it back.
// Here each block of threads gathers the Y of the previous blocks (nets/rife/fused.cuh, like the glue),
// computes the X channels of its input tile in shared memory with the glue's functions (same roundings), then
// sums like conv_kernel<16, …, 3, 2, 1>: same order of the sums. X fits in two slices of 16 channels,
// computed one after the other. The padding of each pixel keeps the first slice's flow for the second; at
// half, it keeps the rounded mean. D1 takes 28 KB of tile and at most 15 KB of gathering, two blocks per
// multiprocessor; only one on Turing (64 KB). At full resolution, only the accumulated flow (channels 24 to
// 27) goes to memory, grouped per pixel, for the end (fused_finish): each pixel by the tile that owns it. At
// half, nothing: the next block's glue redoes its flow from the Y.

namespace kirari::gpu::cuda::rife_native {
namespace {

using G = Geometry<3, 2, 1>;  // stride 2, one row per warp: 65 × 9 input pixels for 32 × 4 outputs
constexpr int kLds = 16 + 8;  // one slice of 16 channels
constexpr std::size_t kDefaultSmem = 48 * 1024;  // a launch does not ask for more than the default carveout

// Pixels of Y that len + 1 consecutive full-resolution points read, on one axis, at a scale: at most
// ceil(len / scale) + 2 points of Z (the fraction of the start and the second neighbour of the bilinear), two
// per pixel of Y.
__host__ __device__ constexpr int glue_span(int len, int scale) {
  const int z = (len + scale - 1) / scale + 1;
  return (z + 1) / 2 + 1;
}

// FP16 values gathered from flow j for a tile of cols × rows points of X; the last flow brings its mask and
// its attributes.
template <int K, int D>
__host__ __device__ constexpr int gathered(int j, int cols, int rows) {
  const int scale = split_scale<K, D>(j);
  return (j == K - 1 ? glue::kLastStride : glue::kFlowStride) * glue_span(D * cols - 1, scale) *
         glue_span(D * rows - 1, scale);
}

// Shared memory of a tile of cols × rows points of X and of its gathering.
template <int K, int D>
constexpr int glue_bytes(int cols, int rows) {
  int halves = cols * rows * kLds;
  for (int j = 0; j < K; ++j) halves += gathered<K, D>(j, cols, rows);
  return halves * static_cast<int>(sizeof(__half));
}

__device__ __forceinline__ std::uint32_t half_bits(float lo, float hi) {
  const __half2 pair = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&pair);
}

// The 16 channels of slice Half of X at a full-resolution point (x, y): slice 0, warps, instant, mask; slice
// 1, attributes, flow, padding zeros. The accumulated flow of the point goes from slice 0 to slice 1 by kept,
// in the pixel's padding.
template <int K, int Half>
__device__ __forceinline__ void glue_point(const FusedGlueParams& g, const relay::RelayCrd (&src)[K], int x,
                                           int y, float (&v)[16], __half* kept) {
  warp::Axis ax{};
  warp::Axis ay{};
  if constexpr (Half == 0) {
    float fl[4];
    relay::flow_sample<K>(g, src, x, y, fl, ax, ay);
    float w[28];
    glue::warp_images<true>(g, x, y, fl, w);
#pragma unroll
    for (int c = 0; c < 14; ++c) v[c] = w[c];
    v[14] = glue::instant(g);
    v[15] = relay::relay_mask(src[K - 1], ax, ay);
    // flow_sample rounds its last sum to FP16. The padding is outside the slice accumulate reads.
    *reinterpret_cast<uint2*>(kept) = make_uint2(half_bits(fl[0], fl[1]), half_bits(fl[2], fl[3]));
  } else {
    const auto& f = g.source[K - 1];
    constexpr float kInverse = 1.F / static_cast<float>(split_scale<K, 1>(K - 1));
    ax = warp::coarse_axis(x, kInverse, 2 * f.width);
    ay = warp::coarse_axis(y, kInverse, 2 * f.height);
    relay::relay_attributes(src[K - 1], ax, ay, v);
#pragma unroll
    for (int k = 0; k < 4; ++k) v[8 + k] = __half2float(kept[k]);
#pragma unroll
    for (int k = 12; k < 16; ++k) v[k] = 0.F;
  }
}

__device__ __forceinline__ __half* flow_slot(const FusedGlueParams& params, std::size_t pixel) {
  const int first = params.x_pitch == kRifeCompactFlowPitch ? 0 : 24;
  return static_cast<__half*>(params.x) + pixel * params.x_pitch + first;
}

// Slice Half of X over the input tile of origin (y0, x0), at stride kLds, even then odd columns (smem_col);
// zeros outside X. Slice 1 also writes the flow of the tile's own pixels into g.x: all except those of the
// first row and the first column, which belong to the neighbouring tiles.
template <int K, int Half>
__device__ __forceinline__ void glue_half(__half* s, const FusedGlueParams& g,
                                          const relay::RelayCrd (&src)[K], int y0, int x0) {
  for (int q = static_cast<int>(threadIdx.x); q < G::kIR * G::kIC; q += kThreads) {
    const int r = q / G::kIC, col = q - r * G::kIC;
    const int y = y0 + r, x = x0 + col;
    __half* const slot = s + (r * G::kIC + smem_col<2, G::kIC>(col)) * kLds;
    float v[16] = {};
    if (y >= 0 && y < g.height && x >= 0 && x < g.width) {
      glue_point<K, Half>(g, src, x, y, v, slot + 16);
      if (Half == 1 && r > 0 && col > 0) {
        const std::size_t pixel =
            static_cast<std::size_t>(y) * static_cast<std::size_t>(g.width) + static_cast<std::size_t>(x);
        *reinterpret_cast<uint2*>(flow_slot(g, pixel)) =
            make_uint2(half_bits(v[8], v[9]), half_bits(v[10], v[11]));
      }
    }
    auto* to = reinterpret_cast<uint4*>(slot);
    to[0] = make_uint4(half_bits(v[0], v[1]), half_bits(v[2], v[3]), half_bits(v[4], v[5]),
                       half_bits(v[6], v[7]));
    to[1] = make_uint4(half_bits(v[8], v[9]), half_bits(v[10], v[11]), half_bits(v[12], v[13]),
                       half_bits(v[14], v[15]));
  }
}

// The layer of the block before the last one, 32 outputs. Its tile, 16 × 4 outputs, keeps a single M16
// fragment per warp, and the flow then the warps are two steps, whose registers are no longer live together.
constexpr int kD2Channels = 32;

struct Narrow {
  static constexpr int kTH = kWarps, kWidth = 16, kIR = (kTH - 1) * 2 + 3, kIC = (kWidth - 1) * 2 + 3;
  static constexpr int kEven = (kIC + 1) / 2;
};

// At scale 4, 8, etc. the change of coarse texel falls between two pairs of points 2x and 2x+1. The same four
// texels are loaded only once.
struct QuadAxes {
  warp::Axis left, right, above, below;
};

// The scales of RIFE's fixed splits are dyadic: the change of texel falls between two pairs (2x, 2x + 1).
__device__ __forceinline__ QuadAxes d2_axes(const FusedFlowSource& source, int x, int y, int scale) {
  const float inv = 1.F / static_cast<float>(scale);
  const auto pair = [&](int at, int n, warp::Axis& a, warp::Axis& b) {
    const float raw = (static_cast<float>(2 * at) + 0.5F) * inv - 0.5F;
    const float limit = static_cast<float>(n - 1);
    const float lo = fminf(fmaxf(raw, 0.F), limit), hi = fminf(fmaxf(raw + inv, 0.F), limit);
    const int i0 = static_cast<int>(lo), i1 = min(i0 + 1, n - 1);
    a = {i0, i1, lo - static_cast<float>(i0)};
    b = {i0, i1, hi - static_cast<float>(i0)};
  };
  QuadAxes axes{};
  pair(x, 2 * source.width, axes.left, axes.right);
  pair(y, 2 * source.height, axes.above, axes.below);
  return axes;
}

__device__ __forceinline__ float4 d2_sample(const warp::Staged& source, int c, const QuadAxes& q) {
  const auto& axis_x = q.left;
  const auto& axis_y = q.above;
  const float a = glue::z_at(source, c, axis_y.i0, axis_x.i0),
              b = glue::z_at(source, c, axis_y.i0, axis_x.i1);
  const float d = glue::z_at(source, c, axis_y.i1, axis_x.i0),
              e = glue::z_at(source, c, axis_y.i1, axis_x.i1);
  return {warp::rounded(warp::lerp2(a, b, d, e, q.left, q.above)),
          warp::rounded(warp::lerp2(a, b, d, e, q.right, q.above)),
          warp::rounded(warp::lerp2(a, b, d, e, q.left, q.below)),
          warp::rounded(warp::lerp2(a, b, d, e, q.right, q.below))};
}

__device__ __forceinline__ float d2_average(float4 v) {
  return ((v.x + v.y) + (v.z + v.w)) * 0.25F;
}

// Each thread keeps its four flows and the mask in the slot it will use for its warps.
template <int K>
__device__ __forceinline__ void d2_stage_motion(__half* s, const FusedGlueParams& g,
                                                const warp::Staged (&src)[K], int x0, int y0) {
  for (int q = static_cast<int>(threadIdx.x); q < Narrow::kIR * Narrow::kIC; q += kThreads) {
    const int r = q / Narrow::kIC, c = q % Narrow::kIC, x = x0 + c, y = y0 + r;
    if (x < 0 || y < 0 || x >= g.out_width || y >= g.out_height) continue;
    auto* slot = s + (r * Narrow::kIC + smem_col<2, Narrow::kIC>(c)) * kLds;
    const auto last = d2_axes(g.source[K - 1], x, y, 4);
    float4 flow[4];
#pragma unroll
    for (int i = 0; i < K; ++i) {
      const int source_scale = split_scale<K, 2>(i);
      const auto axes = i == K - 1 ? last : d2_axes(g.source[i], x, y, source_scale);
      const auto scale = static_cast<float>(source_scale);
#pragma unroll
      for (int ch = 0; ch < 4; ++ch) {
        const float4 a = d2_sample(src[i], ch, axes);
        if (i == 0)
          flow[ch] = {a.x * scale, a.y * scale, a.z * scale, a.w * scale};
        else
          flow[ch] = {warp::rounded(flow[ch].x + a.x * scale), warp::rounded(flow[ch].y + a.y * scale),
                      warp::rounded(flow[ch].z + a.z * scale), warp::rounded(flow[ch].w + a.w * scale)};
      }
    }
    float avg[4];
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
      const float4 z = flow[ch];
      *reinterpret_cast<uint2*>(slot + 4 * ch) = make_uint2(half_bits(z.x, z.y), half_bits(z.z, z.w));
      avg[ch] = d2_average({warp::rounded(z.x * .5F), warp::rounded(z.y * .5F), warp::rounded(z.z * .5F),
                            warp::rounded(z.w * .5F)});
    }
    *reinterpret_cast<uint2*>(slot + 16) = make_uint2(half_bits(avg[0], avg[1]), half_bits(avg[2], avg[3]));
    slot[20] = __float2half_rn(d2_average(d2_sample(src[K - 1], 4, last)));
  }
}

__device__ __forceinline__ void d2_warp_point(float (&v)[28], const FusedGlueParams& g, const __half* slot,
                                              int x, int y, int sample) {
  float fl[4];
#pragma unroll
  for (int ch = 0; ch < 4; ++ch) fl[ch] = __half2float(slot[4 * ch + sample]);
  glue::warp_images<true>(g, x, y, fl, v);
}

__device__ __forceinline__ void d2_warp_staged(__half* s, const FusedGlueParams& g, int x0, int y0) {
  for (int q = static_cast<int>(threadIdx.x); q < Narrow::kIR * Narrow::kIC; q += kThreads) {
    const int r = q / Narrow::kIC, c = q % Narrow::kIC, x = x0 + c, y = y0 + r;
    auto* slot = s + (r * Narrow::kIC + smem_col<2, Narrow::kIC>(c)) * kLds;
    float v[16]{};
    if (x >= 0 && y >= 0 && x < g.out_width && y < g.out_height) {
      float top[28], other[28], bottom[28];
      d2_warp_point(top, g, slot, 2 * x, 2 * y, 0);
      d2_warp_point(other, g, slot, 2 * x + 1, 2 * y, 1);
#pragma unroll
      for (int ch = 0; ch < 14; ++ch) top[ch] += other[ch];
      d2_warp_point(bottom, g, slot, 2 * x, 2 * y + 1, 2);
      d2_warp_point(other, g, slot, 2 * x + 1, 2 * y + 1, 3);
#pragma unroll
      for (int ch = 0; ch < 14; ++ch) v[ch] = (top[ch] + (bottom[ch] + other[ch])) * 0.25F;
      const float t = glue::instant(g);
      v[14] = ((t + t) + (t + t)) * 0.25F;
      v[15] = __half2float(slot[20]);
    }
    auto* to = reinterpret_cast<uint4*>(slot);
    to[0] = make_uint4(half_bits(v[0], v[1]), half_bits(v[2], v[3]), half_bits(v[4], v[5]),
                       half_bits(v[6], v[7]));
    to[1] = make_uint4(half_bits(v[8], v[9]), half_bits(v[10], v[11]), half_bits(v[12], v[13]),
                       half_bits(v[14], v[15]));
  }
}

// The attributes and the mean flows form the second slice of the D2 kernel.
template <int K>
__device__ __forceinline__ void d2_attributes(__half* s, const FusedGlueParams& g,
                                              const warp::Staged (&src)[K], int x0, int y0) {
  for (int q = static_cast<int>(threadIdx.x); q < Narrow::kIR * Narrow::kIC; q += kThreads) {
    const int r = q / Narrow::kIC, c = q % Narrow::kIC, x = x0 + c, y = y0 + r;
    auto* slot = s + (r * Narrow::kIC + smem_col<2, Narrow::kIC>(c)) * kLds;
    uint4 attributes{};
    uint2 flow{};
    if (x >= 0 && y >= 0 && x < g.out_width && y < g.out_height) {
      const auto last = d2_axes(g.source[K - 1], x, y, 4);
      float values[8];
#pragma unroll
      for (int ch = 0; ch < 8; ++ch) values[ch] = d2_average(d2_sample(src[K - 1], 5 + ch, last));
      attributes = make_uint4(half_bits(values[0], values[1]), half_bits(values[2], values[3]),
                              half_bits(values[4], values[5]), half_bits(values[6], values[7]));
      flow = *reinterpret_cast<const uint2*>(slot + 16);
    }
    auto* to = reinterpret_cast<uint4*>(slot);
    to[0] = attributes;
    to[1] = make_uint4(flow.x, flow.y, 0, 0);
  }
}

// The last block's layer: 32 input channels (28 of X and 4 zero) to 16 outputs, in one tile.
constexpr int kD1Channels = 16;

template <int K>
__global__ void __launch_bounds__(kThreads, 2) glue_full(Params p, FusedGlueParams g) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto* s = reinterpret_cast<__half*>(smem_raw);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int ty0 = static_cast<int>(blockIdx.y) * G::kTH, tx0 = static_cast<int>(blockIdx.x) * kTW;
  const int y0 = 2 * ty0 - 1, x0 = 2 * tx0 - 1;

  // The gathering, after the tile: the region of each Y that the tile's pixels in the image read.
  relay::RelayCrd src[K];
  __half* relay = s + G::kIR * G::kIC * kLds;
  const warp::Span px{max(x0, 0), min(x0 + G::kIC - 1, g.width - 1)};
  const warp::Span py{max(y0, 0), min(y0 + G::kIR - 1, g.height - 1)};
#pragma unroll
  for (int j = 0; j < K; ++j) {
    src[j] = relay::stage_relay_crd(g.source[j], j == K - 1, px, py, relay, split_scale<K, 1>(j));
    relay += gathered<K, 1>(j, G::kIC, G::kIR);
  }
  __syncthreads();

  Frag<Acc::kF32> acc[2][kD1Channels / 8];
#pragma unroll
  for (int f = 0; f < 2; ++f)
#pragma unroll
    for (int nt = 0; nt < kD1Channels / 8; ++nt) acc[f][nt].clear();
  // The two slices, like the two rounds of conv_kernel<16, …>: taps 0 to 8 of each.
  glue_half<K, 0>(s, g, src, y0, x0);
  __syncthreads();
  accumulate<16, kD1Channels, 3, 2, 1, Acc::kF32>(acc, s, p.w, 0, 2, 0, 9, warp, lane);
  __syncthreads();
  glue_half<K, 1>(s, g, src, y0, x0);
  __syncthreads();
  accumulate<16, kD1Channels, 3, 2, 1, Acc::kF32>(acc, s, p.w, 1, 2, 0, 9, warp, lane);
  __syncthreads();  // the input tile is no longer read: shared memory receives the output
  stage<kD1Channels, 1, Acc::kF32>(acc, s, p.bias, warp, lane);
  __syncthreads();
  store<kD1Channels, 1, Out::kNhwc>(s, p, ty0, tx0, 0, 0);
}

template <int K>
__global__ void __launch_bounds__(kThreads, 2) glue_staged(Params p, FusedGlueParams g) {
  using N = Narrow;
  constexpr int kNP = kD2Channels / 16, kFrags = kD2Channels / 8, kO = kD2Channels + 8;
  extern __shared__ __align__(16) unsigned char raw[];
  auto* s = reinterpret_cast<__half*>(raw);
  auto* relay = s + N::kIR * N::kIC * kLds;
  const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
  const int yo = static_cast<int>(blockIdx.y) * N::kTH, xo = static_cast<int>(blockIdx.x) * N::kWidth;
  const int y0 = 2 * yo - 1, x0 = 2 * xo - 1;
  const warp::Span px{2 * max(x0, 0), 2 * min(x0 + N::kIC - 1, g.out_width - 1) + 1};
  const warp::Span py{2 * max(y0, 0), 2 * min(y0 + N::kIR - 1, g.out_height - 1) + 1};
  warp::Staged src[K];
#pragma unroll
  for (int i = 0; i < K; ++i) {
    src[i] = glue::stage_source(g.source[i], i == K - 1, px, py, relay, split_scale<K, 2>(i));
    relay += gathered<K, 2>(i, N::kIC, N::kIR);
  }
  __syncthreads();
  Frag<Acc::kF32> a[kFrags];
#pragma unroll
  for (int c = 0; c < kFrags; ++c) a[c].clear();
  const auto conv = [&](int sub) {
    const auto base = smem_u32(s) + static_cast<std::uint32_t>(((lane & 15) * kLds + (lane / 16) * 8) * 2);
#pragma unroll 1
    for (int tap = 0; tap < 9; ++tap) {
      const int dy = tap / 3, dx = tap % 3;
      const int col = ((dx & 1) == 0 ? 0 : N::kEven) + (dx / 2);
      uint4 weights[kNP];
#pragma unroll
      for (int n = 0; n < kNP; ++n) weights[n] = __ldg(p.w + ((tap * 2 + sub) * kNP + n) * 32 + lane);
      std::uint32_t v[4];
      ldmatrix4(v, base + static_cast<std::uint32_t>(((warp * 2 + dy) * N::kIC + col) * kLds * 2));
#pragma unroll
      for (int n = 0; n < kNP; ++n) {
        a[2 * n].mma(v, weights[n].x, weights[n].y);
        a[2 * n + 1].mma(v, weights[n].z, weights[n].w);
      }
    }
  };
  // The two loops give the same slots to the same threads: each reads back its own flow.
  d2_stage_motion<K>(s, g, src, x0, y0);
  d2_warp_staged(s, g, x0, y0);
  __syncthreads();
  conv(0);
  __syncthreads();
  d2_attributes<K>(s, g, src, x0, y0);
  __syncthreads();
  conv(1);
  __syncthreads();
  const int t = lane & 3, g8 = lane / 4;
#pragma unroll
  for (int n = 0; n < kFrags; ++n) {
    const int ch = n * 8 + 2 * t;
    const auto b = __ldg(reinterpret_cast<const float2*>(p.bias + ch));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const auto v = a[n].pair(i);
      const int pixel = warp * N::kWidth + g8 + 8 * i;
      *reinterpret_cast<__half2*>(s + pixel * kO + ch) = to_half2(v.x + b.x, v.y + b.y);
    }
  }
  __syncthreads();
  for (int i = static_cast<int>(threadIdx.x); i < N::kTH * N::kWidth * kFrags; i += kThreads) {
    const int q = i / kFrags, ch = i % kFrags * 8;
    const int y = yo + q / N::kWidth, x = xo + q % N::kWidth;
    if (y >= p.oh || x >= p.ow) continue;
    const auto from = *reinterpret_cast<const uint4*>(s + q * kO + ch);
    const long dst = static_cast<long>(y) * p.ow + x;
    *reinterpret_cast<uint4*>(p.out + dst * p.out_ld + ch) = finish8(from, p, dst, ch);
  }
}

template <int K>
void launch_full(cudaStream_t stream, const Params& p, const FusedGlueParams& g) {
  constexpr std::size_t kBytes = glue_bytes<K, 1>(G::kIC, G::kIR);
  static_assert(kBytes <= kDefaultSmem);
  const dim3 grid(static_cast<unsigned>((p.ow + kTW - 1) / kTW),
                  static_cast<unsigned>((p.oh + kWarps - 1) / kWarps));
  glue_full<K><<<grid, kThreads, kBytes, stream>>>(p, g);
}

template <int K>
void launch_staged(cudaStream_t stream, const Params& p, const FusedGlueParams& g) {
  constexpr std::size_t kBytes = glue_bytes<K, 2>(Narrow::kIC, Narrow::kIR);
  static_assert(kBytes <= kDefaultSmem);
  const dim3 grid(static_cast<unsigned>((p.ow + Narrow::kWidth - 1) / Narrow::kWidth),
                  static_cast<unsigned>((p.oh + Narrow::kTH - 1) / Narrow::kTH));
  glue_staged<K><<<grid, kThreads, kBytes, stream>>>(p, g);
}

template <int K, int D>
bool split_is(std::span<const int> scales) {
  if (scales.size() != K) return false;
  for (int j = 0; j < K; ++j)
    if (scales[static_cast<std::size_t>(j)] != split_scale<K, D>(j)) return false;
  return true;
}

}  // namespace

GlueLaunch pick_glue(std::span<const int> scales, int reduce, int cout) {
  if (reduce == 1 && cout == kD1Channels) {
    if (split_is<3, 1>(scales)) return launch_full<3>;
    if (split_is<4, 1>(scales)) return launch_full<4>;
  }
  if (reduce == 2 && cout == kD2Channels) {
    if (split_is<2, 2>(scales)) return launch_staged<2>;
    if (split_is<3, 2>(scales)) return launch_staged<3>;
  }
  return nullptr;
}

}  // namespace kirari::gpu::cuda::rife_native
