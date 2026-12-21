// The first convolution of a block of the native RIFE with its input computed on the fly (nets/rife/plan.h,
// pick_glue, pick_d2_taps): the relay layout that gathers the flow and the attributes of the previous blocks,
// then the glue kernels at full resolution (D1) and at half (D2). Same roundings and same order of the sums
// as fused_glue followed by conv_kernel (nets/rife/fused.cuh, kernels/conv/conv.cuh). Sections: Glue relay;
// Native glue.
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

#include "gpu/nvidia/kernels/conv/conv.cuh"
#include "gpu/nvidia/nets/rife/fused.cuh"
#include "gpu/nvidia/nets/rife/plan.h"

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

template <int K, bool Fixed>
__device__ __forceinline__ void flow_sample(const FusedGlueParams& g, const warp::Staged (&src)[K], int x,
                                            int y, float (&f)[4], warp::Axis& ax, warp::Axis& ay) {
  glue::flow_at<K, Fixed>(g, src, x, y, f, ax, ay);
}

template <int K, bool Fixed>
__device__ __forceinline__ void flow_sample(const FusedGlueParams& g, const RelayCrd (&src)[K], int x, int y,
                                            float (&f)[4], warp::Axis& ax, warp::Axis& ay) {
#pragma unroll
  for (int j = 0; j < K; ++j) {
    const auto& source = g.source[j];
    const float scale = static_cast<float>(Fixed ? glue::last_scales<K>(j) : source.scale);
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

__device__ __forceinline__ float relay_mask(const warp::Staged& src, const warp::Axis& x,
                                            const warp::Axis& y) {
  return glue::z_enlarge(src, 4, x, y);
}

__device__ __forceinline__ float relay_mask(const RelayCrd& src, const warp::Axis& x, const warp::Axis& y) {
  const auto q = relay_quad(src, x, y);
  const auto* mask = src.mask;
  return warp::rounded(warp::lerp2(__half2float(mask[q.a]), __half2float(mask[q.b]), __half2float(mask[q.d]),
                                   __half2float(mask[q.e]), x, y));
}

__device__ __forceinline__ void relay_attributes(const warp::Staged& src, const warp::Axis& x,
                                                 const warp::Axis& y, float (&v)[16]) {
#pragma unroll
  for (int k = 0; k < 8; ++k) v[k] = glue::z_enlarge(src, 5 + k, x, y);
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
// pick_glue): the last block at full resolution (D = 1), or the one before at half (D = 2, each point of X
// the mean of four full-resolution points, like fused_glue). At full resolution, the last block's X weighs 64
// bytes per pixel (134 MB at 1920 × 1088), 33 MB at half: the glue used to write it, the convolution read it
// back. Here each block of threads gathers the Y of the previous blocks (nets/rife/fused.cuh, like the glue),
// computes the X channels of its input tile in shared memory with the glue's functions (same roundings), then
// sums like conv_kernel<16, CT, 3, 2, 1>: same tile, same order of the sums. X fits in two slices of 16
// channels, computed one after the other. The padding of each pixel keeps the first slice's flow for the
// second; at half, it keeps the rounded mean. It takes 28 KB of tile and at most 15 KB of gathering (scales
// of at least 2, which glue_layer requires), two blocks per multiprocessor; only one on Turing (64 KB). At
// full resolution, only the accumulated flow (channels 24 to 27) goes to memory, grouped per pixel, for the
// end (fused_finish): each pixel by the tile that owns it. At half, nothing: the next block's glue redoes its
// flow from the Y.

namespace kirari::gpu::cuda::rife_native {
namespace {

using G = Geometry<3, 2, 1>;  // stride 2, one row per warp: 65 × 9 input pixels for 32 × 4 outputs
constexpr int kLds = 16 + 8;  // one slice of 16 channels
constexpr int kDirectD1Height = 1088, kDirectD1Width = 1920;

__device__ __forceinline__ std::uint32_t half_bits(float lo, float hi) {
  const __half2 pair = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const std::uint32_t*>(&pair);
}

// The 16 channels of slice Half of X at a full-resolution point (x, y): slice 0, warps, instant, mask; slice
// 1, attributes, flow × 1/d, padding zeros. fl: the accumulated flow at the point.
template <int K, int Half, bool Reuse, bool Packed, bool Fixed = false, class Relay = warp::Staged>
__device__ __forceinline__ void glue_point(const FusedGlueParams& g, const Relay (&src)[K], int x, int y,
                                           float flow_scale, float (&v)[16], float (&fl)[4],
                                           const __half* cached = nullptr) {
  warp::Axis ax{};
  warp::Axis ay{};
  if constexpr (Half == 1 && Reuse) {
    const auto& f = g.source[K - 1];
    const float inv = Fixed ? 0.5F : 1.F / static_cast<float>(f.scale);
    ax = warp::coarse_axis(x, inv, 2 * f.width);
    ay = warp::coarse_axis(y, inv, 2 * f.height);
#pragma unroll
    for (int k = 0; k < 4; ++k) fl[k] = cached != nullptr ? __half2float(cached[k]) : 0.F;
  } else {
    relay::flow_sample<K, Fixed>(g, src, x, y, fl, ax, ay);
  }
  if constexpr (Half == 0) {
    float w[28];
    glue::warp_images<Packed>(g, x, y, fl, w);
#pragma unroll
    for (int c = 0; c < 14; ++c) v[c] = w[c];
    v[14] = glue::instant(g);
    v[15] = relay::relay_mask(src[K - 1], ax, ay);
  } else {
    relay::relay_attributes(src[K - 1], ax, ay, v);
#pragma unroll
    for (int k = 0; k < 4; ++k) v[8 + k] = warp::rounded(fl[k] * flow_scale);
#pragma unroll
    for (int k = 12; k < 16; ++k) v[k] = 0.F;
  }
}

__device__ __forceinline__ __half* flow_slot(const FusedGlueParams& params, std::size_t pixel) {
  const int first = params.x_pitch == kRifeCompactFlowPitch ? 0 : 24;
  return static_cast<__half*>(params.x) + pixel * params.x_pitch + first;
}

// At half, each pixel keeps the same four full-resolution taps and the same order of summation.
template <int K, int Half, bool Reuse, bool Packed>
__device__ __forceinline__ void glue_half_resolution(__half* slot, const FusedGlueParams& g,
                                                     const warp::Staged (&src)[K], int x, int y,
                                                     float (&v)[16]) {
  float fl[4];
  float top[16];
  float a[16];
  float top_flow[4], bottom_flow[4];
  glue_point<K, Half, Reuse, Packed>(g, src, 2 * x, 2 * y, 0.5F, top, fl);
  if constexpr (Reuse && Half == 0) {
#pragma unroll
    for (int k = 0; k < 4; ++k) top_flow[k] = warp::rounded(fl[k] * 0.5F);
  }
  glue_point<K, Half, Reuse, Packed>(g, src, 2 * x + 1, 2 * y, 0.5F, a, fl);
  if constexpr (Reuse && Half == 0) {
#pragma unroll
    for (int k = 0; k < 4; ++k) top_flow[k] += warp::rounded(fl[k] * 0.5F);
  }
#pragma unroll
  for (int c = 0; c < 16; ++c) top[c] += a[c];
  glue_point<K, Half, Reuse, Packed>(g, src, 2 * x, 2 * y + 1, 0.5F, v, fl);
  if constexpr (Reuse && Half == 0) {
#pragma unroll
    for (int k = 0; k < 4; ++k) bottom_flow[k] = warp::rounded(fl[k] * 0.5F);
  }
  glue_point<K, Half, Reuse, Packed>(g, src, 2 * x + 1, 2 * y + 1, 0.5F, a, fl);
#pragma unroll
  for (int c = 0; c < 16; ++c) v[c] = (top[c] + (v[c] + a[c])) * 0.25F;
  if constexpr (Reuse && Half == 0) {
    // Like Half=1 without a cache: FP16 per point, sum ((00 + 01) + (10 + 11)), then FP16 storage.
#pragma unroll
    for (int k = 0; k < 4; ++k)
      fl[k] = (top_flow[k] + (bottom_flow[k] + warp::rounded(fl[k] * 0.5F))) * 0.25F;
    *reinterpret_cast<uint2*>(slot + 16) = make_uint2(half_bits(fl[0], fl[1]), half_bits(fl[2], fl[3]));
  } else if constexpr (Reuse) {
#pragma unroll
    for (int k = 0; k < 4; ++k) v[8 + k] = __half2float(slot[16 + k]);
  }
}

// Slice Half of X over the input tile of origin (y0, x0), at stride kLds, even then odd columns (smem_col);
// zeros outside X. D = 1: the full-resolution point itself; slice 1 also writes the flow of the tile's own
// pixels into g.x: all except those of the first row and the first column, which belong to the neighbouring
// tiles. D = 2: the mean of points (2x + tx, 2y + ty), summed in the order of warp::sum_quad (fused_glue):
// ((00 + 10) + (01 + 11)) / 4.
template <int K, int D, int Half, bool Reuse, bool Packed, class Geo = G, bool Fixed = false,
          class Relay = warp::Staged>
__device__ __forceinline__ void glue_half(__half* s, const FusedGlueParams& g, const Relay (&src)[K], int y0,
                                          int x0) {
  static_assert(D == 1 || D == 2, "full resolution or half");
  static_assert(!Reuse || K > 1);
  const int xh = D == 1 ? g.height : g.out_height, xw = D == 1 ? g.width : g.out_width;
  for (int q = static_cast<int>(threadIdx.x); q < Geo::kIR * Geo::kIC; q += kThreads) {
    const int r = q / Geo::kIC, col = q - r * Geo::kIC;
    const int y = y0 + r, x = x0 + col;
    __half* const slot = s + (r * Geo::kIC + smem_col<2, Geo::kIC>(col)) * kLds;
    float v[16] = {};
    if (y >= 0 && y < xh && x >= 0 && x < xw) {
      if constexpr (D == 1) {
        float fl[4];
        glue_point<K, Half, Reuse, Packed, Fixed>(g, src, x, y, 1.F, v, fl, slot + 16);
        if constexpr (Reuse && Half == 0) {
          // flow_at rounds its last Add to FP16. The padding is outside the slice accumulate reads.
          *reinterpret_cast<uint2*>(slot + 16) = make_uint2(half_bits(fl[0], fl[1]), half_bits(fl[2], fl[3]));
        }
        if (Half == 1 && r > 0 && col > 0) {
          const std::size_t pixel =
              static_cast<std::size_t>(y) * static_cast<std::size_t>(g.width) + static_cast<std::size_t>(x);
          *reinterpret_cast<uint2*>(flow_slot(g, pixel)) =
              make_uint2(half_bits(v[8], v[9]), half_bits(v[10], v[11]));
        }
      } else {
        glue_half_resolution<K, Half, Reuse, Packed>(slot, g, src, x, y, v);
      }
    }
    auto* to = reinterpret_cast<uint4*>(slot);
    to[0] = make_uint4(half_bits(v[0], v[1]), half_bits(v[2], v[3]), half_bits(v[4], v[5]),
                       half_bits(v[6], v[7]));
    to[1] = make_uint4(half_bits(v[8], v[9]), half_bits(v[10], v[11]), half_bits(v[12], v[13]),
                       half_bits(v[14], v[15]));
  }
}

// At scale 4, 8, etc. the change of coarse texel falls between two pairs of points 2x and 2x+1. The same four
// texels are loaded only once.
struct QuadAxes {
  warp::Axis left, right, above, below;
};

template <bool Fixed>
__device__ __forceinline__ QuadAxes d2_axes(const FusedFlowSource& source, int x, int y, int scale) {
  const float inv = 1.F / static_cast<float>(scale);
  if constexpr (!Fixed) {
    return {.left = warp::coarse_axis(2 * x, inv, 2 * source.width),
            .right = warp::coarse_axis(2 * x + 1, inv, 2 * source.width),
            .above = warp::coarse_axis(2 * y, inv, 2 * source.height),
            .below = warp::coarse_axis(2 * y + 1, inv, 2 * source.height)};
  } else {
    // For these dyadic scales, the change of texel falls between two pairs (2x, 2x + 1).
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
}

[[maybe_unused]] __device__ __forceinline__ float4 d2_sample(const warp::Staged& source, int c,
                                                             const QuadAxes& q) {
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

[[maybe_unused]] __device__ __forceinline__ float d2_average(float4 v) {
  return ((v.x + v.y) + (v.z + v.w)) * 0.25F;
}

// Each thread keeps its four flows and the mask in the slot it will use for its warps.
template <int K, bool Fixed, class Geo>
__device__ __forceinline__ void d2_stage_motion(__half* s, const FusedGlueParams& g,
                                                const warp::Staged (&src)[K], int x0, int y0) {
  for (int q = static_cast<int>(threadIdx.x); q < Geo::kIR * Geo::kIC; q += kThreads) {
    const int r = q / Geo::kIC, c = q % Geo::kIC, x = x0 + c, y = y0 + r;
    if (x < 0 || y < 0 || x >= g.out_width || y >= g.out_height) continue;
    auto* slot = s + (r * Geo::kIC + smem_col<2, Geo::kIC>(c)) * kLds;
    const auto last = d2_axes<Fixed>(g.source[K - 1], x, y, Fixed ? 4 : g.source[K - 1].scale);
    float4 flow[4];
#pragma unroll
    for (int i = 0; i < K; ++i) {
      int source_scale = g.source[i].scale;
      if constexpr (Fixed) source_scale = glue::last_scales<K + 1>(i);
      const auto axes = i == K - 1 ? last : d2_axes<Fixed>(g.source[i], x, y, source_scale);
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

template <bool Packed>
__device__ __forceinline__ void d2_warp_point(float (&v)[28], const FusedGlueParams& g, const __half* slot,
                                              int x, int y, int sample) {
  float fl[4];
#pragma unroll
  for (int ch = 0; ch < 4; ++ch) fl[ch] = __half2float(slot[4 * ch + sample]);
  glue::warp_images<Packed>(g, x, y, fl, v);
}

template <bool Packed, class Geo>
__device__ __forceinline__ void d2_warp_staged(__half* s, const FusedGlueParams& g, int x0, int y0) {
  for (int q = static_cast<int>(threadIdx.x); q < Geo::kIR * Geo::kIC; q += kThreads) {
    const int r = q / Geo::kIC, c = q % Geo::kIC, x = x0 + c, y = y0 + r;
    auto* slot = s + (r * Geo::kIC + smem_col<2, Geo::kIC>(c)) * kLds;
    float v[16]{};
    if (x >= 0 && y >= 0 && x < g.out_width && y < g.out_height) {
      float top[28], other[28], bottom[28];
      d2_warp_point<Packed>(top, g, slot, 2 * x, 2 * y, 0);
      d2_warp_point<Packed>(other, g, slot, 2 * x + 1, 2 * y, 1);
#pragma unroll
      for (int ch = 0; ch < 14; ++ch) top[ch] += other[ch];
      d2_warp_point<Packed>(bottom, g, slot, 2 * x, 2 * y + 1, 2);
      d2_warp_point<Packed>(other, g, slot, 2 * x + 1, 2 * y + 1, 3);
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
template <int K, bool Fixed, class Geo>
__device__ __forceinline__ void d2_attributes(__half* s, const FusedGlueParams& g,
                                              const warp::Staged (&src)[K], int x0, int y0) {
  for (int q = static_cast<int>(threadIdx.x); q < Geo::kIR * Geo::kIC; q += kThreads) {
    const int r = q / Geo::kIC, c = q % Geo::kIC, x = x0 + c, y = y0 + r;
    auto* slot = s + (r * Geo::kIC + smem_col<2, Geo::kIC>(c)) * kLds;
    uint4 attributes{};
    uint2 flow{};
    if (x >= 0 && y >= 0 && x < g.out_width && y < g.out_height) {
      const auto last = d2_axes<Fixed>(g.source[K - 1], x, y, Fixed ? 4 : g.source[K - 1].scale);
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

// The layer: 32 input channels (28 of X and 4 zero) to CT outputs, in one tile (blockIdx.z = 0).
template <int K, int D, int CT, Acc A, bool Reuse, bool Packed, bool D2Taps = false, bool FixedD1 = false,
          bool CrdRelay = false>
__global__ void __launch_bounds__(kThreads, 2) glue_conv_kernel(Params p, FusedGlueParams g) {
  static_assert(!FixedD1 || D == 1);
  static_assert(!CrdRelay || FixedD1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
  constexpr bool kTaps = D2Taps;
#else
  constexpr bool kTaps = false;
#endif
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto* s = reinterpret_cast<__half*>(smem_raw);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int ty0 = static_cast<int>(blockIdx.y) * G::kTH, tx0 = static_cast<int>(blockIdx.x) * kTW;
  const int y0 = 2 * ty0 - 1, x0 = 2 * tx0 - 1;

  // The gathering, after the tile: the region of each Y that the tile's pixels in the image read.
  std::conditional_t<CrdRelay, relay::RelayCrd, warp::Staged> src[K];
  if constexpr (FixedD1) {
    g.height = g.out_height = kDirectD1Height;
    g.width = g.out_width = kDirectD1Width;
    g.x_pitch = kRifeCompactFlowPitch;
#pragma unroll
    for (int j = 0; j < K; ++j) {
      auto& f = g.source[j];
      f.width = kDirectD1Width / (2 * glue::last_scales<K>(j));
      f.height = kDirectD1Height / (2 * glue::last_scales<K>(j));
      f.pitch = glue::kLastStride;
    }
  }
  __half* relay = s + G::kIR * G::kIC * kLds;
  const int xh = D == 1 ? g.height : g.out_height, xw = D == 1 ? g.width : g.out_width;
  const warp::Span px{D * max(x0, 0), D * min(x0 + G::kIC - 1, xw - 1) + D - 1};
  const warp::Span py{D * max(y0, 0), D * min(y0 + G::kIR - 1, xh - 1) + D - 1};
#pragma unroll
  for (int j = 0; j < K; ++j) {
    int scale = g.source[j].scale;
    if constexpr (FixedD1) scale = glue::last_scales<K>(j);
    if constexpr (CrdRelay)
      src[j] = relay::stage_relay_crd(g.source[j], j == K - 1, px, py, relay, scale);
    else
      src[j] = glue::stage_source(g.source[j], j == K - 1, px, py, relay, FixedD1 ? scale : 0);
    relay += (j == K - 1 ? glue::kLastStride : glue::kFlowStride) * glue_capacity(scale, D);
  }
  __syncthreads();

  Frag<A> acc[2][CT / 8];
#pragma unroll
  for (int f = 0; f < 2; ++f)
#pragma unroll
    for (int nt = 0; nt < CT / 8; ++nt) acc[f][nt].clear();
  // The two slices, like the two rounds of conv_kernel<16, …>: taps 0 to 8 of each.
  glue_half<K, D, 0, Reuse, Packed, G, FixedD1>(s, g, src, y0, x0);
  __syncthreads();
  accumulate<16, CT, 3, 2, 1, A>(acc, s, p.w, 0, 2, 0, 9, warp, lane);
  __syncthreads();
  if constexpr (kTaps)
    d2_attributes<K, false, G>(s, g, src, x0, y0);
  else
    glue_half<K, D, 1, Reuse, Packed, G, FixedD1>(s, g, src, y0, x0);
  __syncthreads();
  accumulate<16, CT, 3, 2, 1, A>(acc, s, p.w, 1, 2, 0, 9, warp, lane);
  __syncthreads();  // the input tile is no longer read: shared memory receives the output
  stage<CT, 1, A>(acc, s, p.bias, warp, lane);
  __syncthreads();
  store<CT, 1, Out::kNhwc>(s, p, ty0, tx0, 0, 0);
}

// The flows and the mask take five values of the padding. The warp starts again from their values already
// rounded to FP16 and the second slice keeps the same flow cache as with the wide tile.
template <int K, class Geo, bool Fixed>
__device__ __forceinline__ void stage_motion(__half* s, const FusedGlueParams& g,
                                             const warp::Staged (&src)[K], int x0, int y0) {
  for (int q = static_cast<int>(threadIdx.x); q < Geo::kIR * Geo::kIC; q += kThreads) {
    const int row = q / Geo::kIC, col = q % Geo::kIC;
    const int y = y0 + row, x = x0 + col;
    const int h = g.height, w = g.width;
    if (x < 0 || x >= w || y < 0 || y >= h) continue;
    warp::Axis ax{}, ay{};
    float f[4];
    glue::flow_at<K, Fixed>(g, src, x, y, f, ax, ay);
    auto* slot = s + (row * Geo::kIC + smem_col<2, Geo::kIC>(col)) * kLds;
    const auto pack = make_uint2(half_bits(f[0], f[1]), half_bits(f[2], f[3]));
    *reinterpret_cast<uint2*>(slot + 16) = pack;
    slot[20] = __float2half_rn(glue::z_enlarge(src[K - 1], 4, ax, ay));
  }
}

template <class Geo, bool Packed>
__device__ __forceinline__ void warp_staged_tile(__half* s, const FusedGlueParams& g, int x0, int y0) {
  for (int q = static_cast<int>(threadIdx.x); q < Geo::kIR * Geo::kIC; q += kThreads) {
    const int r = q / Geo::kIC, c = q % Geo::kIC;
    const int x = x0 + c, y = y0 + r;
    auto* slot = s + (r * Geo::kIC + smem_col<2, Geo::kIC>(c)) * kLds;
    float v[28]{};
    if (x >= 0 && x < g.width && y >= 0 && y < g.height) {
      const auto pack = *reinterpret_cast<const uint2*>(slot + 16);
      const float2 a = unpack_half2(pack.x), b = unpack_half2(pack.y);
      const float flow[4]{a.x, a.y, b.x, b.y};
      glue::warp_images<Packed>(g, x, y, flow, v);
      v[14] = glue::instant(g);
      v[15] = __half2float(slot[20]);
    }
    auto* to = reinterpret_cast<uint4*>(slot);
    to[0] = make_uint4(half_bits(v[0], v[1]), half_bits(v[2], v[3]), half_bits(v[4], v[5]),
                       half_bits(v[6], v[7]));
    to[1] = make_uint4(half_bits(v[8], v[9]), half_bits(v[10], v[11]), half_bits(v[12], v[13]),
                       half_bits(v[14], v[15]));
  }
}

struct Narrow {
  static constexpr int kTH = kWarps, kWidth = kStagedGlueWidth, kIR = (kTH - 1) * 2 + 3,
                       kIC = (kWidth - 1) * 2 + 3;
  static constexpr int kEven = (kIC + 1) / 2;
};

// The 16 × 4 tile keeps a single M16 fragment per warp. With the warp and flow computations in two steps,
// their register use is no longer simultaneous.
template <int K, bool Packed, bool Fixed = false, int D = 1, Acc A = Acc::kF16>
__global__ void __launch_bounds__(kThreads, 2) glue_staged(Params p, FusedGlueParams g) {
  using N = Narrow;
  static_assert(D == 1 || D == 2);
  constexpr int CT = 16 * D, Rows = 1;
  constexpr int kNP = CT / 16, kO = CT + 8;
  extern __shared__ __align__(16) unsigned char raw[];
  auto* s = reinterpret_cast<__half*>(raw);
  auto* relay = s + N::kIR * N::kIC * kLds;
  const int warp = static_cast<int>(threadIdx.x) / 32, lane = static_cast<int>(threadIdx.x) % 32;
  const int yo = static_cast<int>(blockIdx.y) * N::kTH, xo = static_cast<int>(blockIdx.x) * N::kWidth;
  const int y0 = 2 * yo - 1, x0 = 2 * xo - 1;
  const int xh = D == 1 ? g.height : g.out_height, xw = D == 1 ? g.width : g.out_width;
  const warp::Span px{D * max(x0, 0), D * min(x0 + N::kIC - 1, xw - 1) + D - 1};
  const warp::Span py{D * max(y0, 0), D * min(y0 + N::kIR - 1, xh - 1) + D - 1};
  warp::Staged src[K];
#pragma unroll
  for (int i = 0; i < K; ++i) {
    const auto& f = g.source[i];
    int scale = f.scale;
    if constexpr (Fixed) scale = glue::last_scales<K + D - 1>(i);
    src[i] = glue::stage_source(f, i == K - 1, px, py, relay, Fixed ? scale : 0);
    relay += (i == K - 1 ? glue::kLastStride : glue::kFlowStride) * glue_span(D * N::kIC - 1, scale) *
             glue_span(D * N::kIR - 1, scale);
  }
  __syncthreads();
  Frag<A> a[Rows][CT / 8];
#pragma unroll
  for (int row = 0; row < Rows; ++row)
#pragma unroll
    for (int c = 0; c < CT / 8; ++c) a[row][c].clear();
  const auto conv = [&](int sub) {
    const auto base = smem_u32(s) + static_cast<std::uint32_t>(((lane & 15) * kLds + (lane / 16) * 8) * 2);
#pragma unroll 1
    for (int tap = 0; tap < 9; ++tap) {
      const int dy = tap / 3, dx = tap % 3;
      const int col = ((dx & 1) == 0 ? 0 : N::kEven) + (dx / 2);
      uint4 weights[kNP];
#pragma unroll
      for (int n = 0; n < kNP; ++n) weights[n] = __ldg(p.w + ((tap * 2 + sub) * kNP + n) * 32 + lane);
#pragma unroll
      for (int row = 0; row < Rows; ++row) {
        const int y = (warp * Rows + row) * 2 + dy;
        std::uint32_t v[4];
        ldmatrix4(v, base + static_cast<std::uint32_t>((y * N::kIC + col) * kLds * 2));
#pragma unroll
        for (int n = 0; n < kNP; ++n) {
          a[row][2 * n].mma(v, weights[n].x, weights[n].y);
          a[row][2 * n + 1].mma(v, weights[n].z, weights[n].w);
        }
      }
    }
  };
  // The two loops give the same slots to the same threads: each reads back its own flow.
  if constexpr (D == 1) {
    stage_motion<K, N, Fixed>(s, g, src, x0, y0);
    warp_staged_tile<N, Packed>(s, g, x0, y0);
  } else {
    d2_stage_motion<K, Fixed, N>(s, g, src, x0, y0);
    d2_warp_staged<Packed, N>(s, g, x0, y0);
  }
  __syncthreads();
  conv(0);
  __syncthreads();
  if constexpr (D == 1)
    glue_half<K, 1, 1, true, Packed, N, Fixed>(s, g, src, y0, x0);
  else
    d2_attributes<K, Fixed, N>(s, g, src, x0, y0);
  __syncthreads();
  conv(1);
  __syncthreads();
  const int t = lane & 3, g8 = lane / 4;
#pragma unroll
  for (int row = 0; row < Rows; ++row)
#pragma unroll
    for (int n = 0; n < CT / 8; ++n) {
      const int ch = n * 8 + 2 * t;
      const auto b = __ldg(reinterpret_cast<const float2*>(p.bias + ch));
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const auto v = a[row][n].pair(i);
        const int pixel = (warp * Rows + row) * N::kWidth + g8 + 8 * i;
        *reinterpret_cast<__half2*>(s + pixel * kO + ch) = to_half2(v.x + b.x, v.y + b.y);
      }
    }
  __syncthreads();
  for (int i = static_cast<int>(threadIdx.x); i < N::kTH * N::kWidth * (CT / 8); i += kThreads) {
    const int q = i / (CT / 8), ch = i % (CT / 8) * 8;
    const int y = yo + q / N::kWidth, x = xo + q % N::kWidth;
    if (y >= p.oh || x >= p.ow) continue;
    const auto from = *reinterpret_cast<const uint4*>(s + q * kO + ch);
    const long dst = static_cast<long>(y) * p.ow + x;
    *reinterpret_cast<uint4*>(p.out + dst * p.out_ld + ch) = finish8(from, p, dst, ch);
  }
}

template <int K, bool Fixed = false>
void staged_one(dim3 grid, int smem, cudaStream_t stream, const Params& p, const FusedGlueParams& g) {
  if (g.encode_hwc4)
    glue_staged<K, true, Fixed><<<grid, kThreads, static_cast<std::size_t>(smem), stream>>>(p, g);
  else
    glue_staged<K, false><<<grid, kThreads, static_cast<std::size_t>(smem), stream>>>(p, g);
}

template <int K, int D, int CT, Acc A>
void glue_one(dim3 grid, int smem, cudaStream_t stream, const Params& p, const FusedGlueParams& g) {
  if (g.encode_hwc4)
    glue_conv_kernel<K, D, CT, A, true, true>
        <<<grid, kThreads, static_cast<std::size_t>(smem), stream>>>(p, g);
  else
    glue_conv_kernel<K, D, CT, A, true, false>
        <<<grid, kThreads, static_cast<std::size_t>(smem), stream>>>(p, g);
}

template <int K, int D, Acc A>
GlueLaunch by_tile(int ct) {
  if (ct == 16) return glue_one<K, D, 16, A>;
  if (ct == 32) return glue_one<K, D, 32, A>;
  return nullptr;
}

// RIFE's splits: 4.25 (8, 8, 4, 2, 1) and 4.22 lite (8, 4, 2, 1). The last block after three or four flows,
// the one before at half after two or three.
template <int K, bool Fixed, Acc A = Acc::kF16>
void d2_taps_one(dim3 grid, int smem, cudaStream_t stream, const Params& p, const FusedGlueParams& g) {
  if (g.encode_hwc4) {
    int halves = Narrow::kIR * Narrow::kIC * kLds;
    for (int j = 0; j < K; ++j) {
      const int scale = g.source[j].scale;
      halves += (j + 1 == K ? glue::kLastStride : glue::kFlowStride) * glue_span(2 * Narrow::kIC - 1, scale) *
                glue_span(2 * Narrow::kIR - 1, scale);
    }
    grid.x = static_cast<unsigned>((p.ow + Narrow::kWidth - 1) / Narrow::kWidth);
    glue_staged<K, true, Fixed, 2, A><<<grid, kThreads, static_cast<std::size_t>(halves) * 2, stream>>>(p, g);
  } else {
    // In planes, the wide tile keeps the original evaluation of the flow.
    glue_conv_kernel<K, 2, 32, A, true, false, true>
        <<<grid, kThreads, static_cast<std::size_t>(smem), stream>>>(p, g);
  }
}

template <int K>
bool match_scales(std::span<const int> scales) {
  for (std::size_t i = 0; i < scales.size(); ++i)
    if (scales[i] != glue::last_scales<K>(static_cast<int>(i))) return false;
  return true;
}

template <int K>
bool match_d1_sources(const FusedGlueParams& g) {
  if (!g.encode_hwc4 || g.x_pitch != kRifeCompactFlowPitch || g.width != kDirectD1Width ||
      g.height != kDirectD1Height || g.out_width != g.width || g.out_height != g.height || g.flows != K)
    return false;
  for (int j = 0; j < K; ++j) {
    const auto& f = g.source[j];
    const int scale = glue::last_scales<K>(j);
    if (f.scale != scale || f.pitch != glue::kLastStride || f.width != kDirectD1Width / (2 * scale) ||
        f.height != kDirectD1Height / (2 * scale))
      return false;
  }
  return true;
}

template <int K>
void d1_direct_one(dim3 grid, int smem, cudaStream_t stream, const Params& p, const FusedGlueParams& g) {
  if (match_d1_sources<K>(g)) {
    glue_conv_kernel<K, 1, 16, Acc::kF32, true, true, false, true, true>
        <<<grid, kThreads, static_cast<std::size_t>(smem), stream>>>(p, g);
  } else {
    glue_one<K, 1, 16, Acc::kF32>(grid, smem, stream, p, g);
  }
}

template <Acc A>
GlueLaunch by_flows(int flows, int reduce, int ct) {
  if (reduce == 1 && flows == 3) return by_tile<3, 1, A>(ct);
  if (reduce == 1 && flows == 4) return by_tile<4, 1, A>(ct);
  if (reduce == 2 && flows == 2) return by_tile<2, 2, A>(ct);
  if (reduce == 2 && flows == 3) return by_tile<3, 2, A>(ct);
  return nullptr;
}

}  // namespace

GlueLaunch pick_glue(ConvSums sums, int flows, int reduce, int ct) {
  switch (sums) {
    case ConvSums::kF16:
      return by_flows<Acc::kF16>(flows, reduce, ct);
    case ConvSums::kMixed:
      return by_flows<Acc::kMixed>(flows, reduce, ct);
    case ConvSums::kF32:
      return by_flows<Acc::kF32>(flows, reduce, ct);
  }
  return nullptr;
}

GlueLaunch pick_d2_taps(std::span<const int> scales) {
  if (scales.size() == 2) return match_scales<3>(scales) ? d2_taps_one<2, true> : d2_taps_one<2, false>;
  if (scales.size() == 3) return match_scales<4>(scales) ? d2_taps_one<3, true> : d2_taps_one<3, false>;
  return nullptr;
}

GlueLaunch pick_d2_direct32(std::span<const int> scales) {
  if (scales.size() == 2 && match_scales<3>(scales)) return d2_taps_one<2, true, Acc::kF32>;
  if (scales.size() == 3 && match_scales<4>(scales)) return d2_taps_one<3, true, Acc::kF32>;
  return nullptr;
}

GlueLaunch pick_d1_direct32(std::span<const int> scales) {
  if (scales.size() == 3 && match_scales<3>(scales)) return d1_direct_one<3>;
  if (scales.size() == 4 && match_scales<4>(scales)) return d1_direct_one<4>;
  return nullptr;
}

template <int K>
GlueLaunch staged_scales(std::span<const int> scales) {
  return match_scales<K>(scales) ? staged_one<K, true> : staged_one<K>;
}

GlueLaunch pick_staged_glue(std::span<const int> scales) {
  if (scales.size() == 3) return staged_scales<3>(scales);
  if (scales.size() == 4) return staged_scales<4>(scales);
  return nullptr;
}

int staged_glue_smem(std::span<const int> scales) {
  int halves = Narrow::kIR * Narrow::kIC * kLds;
  for (std::size_t j = 0; j < scales.size(); ++j)
    halves += (j + 1 == scales.size() ? glue::kLastStride : glue::kFlowStride) *
              glue_span(Narrow::kIC - 1, scales[j]) * glue_span(Narrow::kIR - 1, scales[j]);
  return halves * 2;
}

int glue_smem(std::span<const int> scales, int reduce) {
  int halves = G::kIR * G::kIC * kLds;
  for (std::size_t j = 0; j < scales.size(); ++j)
    halves +=
        (j + 1 == scales.size() ? glue::kLastStride : glue::kFlowStride) * glue_capacity(scales[j], reduce);
  return halves * 2;
}

}  // namespace kirari::gpu::cuda::rife_native
