// Sections: Glue between the blocks; End of the network.
//
// The fused RIFE glue at the point (nets/rife/kernels.h): the 28 channels of X_k at a full-resolution point,
// from the Y of the previous blocks gathered into shared memory (warp.cuh), the input and the two encodings.
// Shared by the glue (fused_glue, nets/rife/fused_kernels.cu) and by the first convolution of the last block
// of the native RIFE, which computes it on the fly and only writes the flow of X (nets/rife/glue.cu): the
// same functions, hence the same roundings.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/warp/warp.cuh"
#include "gpu/nvidia/nets/rife/kernels.h"

// --- Glue between the blocks ---

namespace kirari::gpu::cuda::glue {

// Gathered channels per pixel of Y: 16 for a flow alone (the 4 flow channels of Z at its four parities), 56
// for the last block (flow, mask, attributes: 52 channels, padded to the HWC8 stride).
constexpr int kFlowStride = 16;
constexpr int kLastStride = 56;

// Scales of the last block in the RIFE 4.25 and 4.22 Lite splits.
template <int K>
__host__ __device__ constexpr int last_scales(int i) {
  static_assert(K == 3 || K == 4);
  return i < K - 3 ? 8 : 1 << (K - i);
}

// Z (DepthToSpace CRD of Y, factor 2) read from a gathered Y: Z[c][zy][zx] = Y[4c + 2 (zy & 1) + (zx & 1)].
__device__ __forceinline__ float z_at(const warp::Staged& s, int c, int zy, int zx) {
  return __half2float(s.at(zy >> 1, zx >> 1)[4 * c + 2 * (zy & 1) + (zx & 1)]);
}

// Half-pixel bilinear Resize of channel c of Z at the full-resolution point, rounded to FP16 like the output
// of the graph's Resize.
__device__ __forceinline__ float z_enlarge(const warp::Staged& s, int c, const warp::Axis& ax,
                                           const warp::Axis& ay) {
  return warp::rounded(warp::lerp2(z_at(s, c, ay.i0, ax.i0), z_at(s, c, ay.i0, ax.i1),
                                   z_at(s, c, ay.i1, ax.i0), z_at(s, c, ay.i1, ax.i1), ax, ay));
}

// Gathers into at the region of f's Y that the full-resolution points px × py read: the 16 flow channels, or
// the last block's 52 (last). All the block's threads take part; the caller synchronizes.
__device__ __forceinline__ warp::Staged stage_source(const FusedFlowSource& f, bool last, warp::Span px,
                                                     warp::Span py, __half* at, int scale = 0) {
  const float inv = 1.0F / static_cast<float>(scale == 0 ? f.scale : scale);
  const warp::Span zr = warp::coarse_span(py.lo, py.hi, inv, 2 * f.height);
  const warp::Span zc = warp::coarse_span(px.lo, px.hi, inv, 2 * f.width);
  const warp::Span rows{zr.lo >> 1, zr.hi >> 1};
  const warp::Span cols{zc.lo >> 1, zc.hi >> 1};
  const int stride = last ? kLastStride : kFlowStride;
  warp::stage_region(at, stride, static_cast<const __half*>(f.y), f.height, f.width, f.pitch, 0,
                     last ? 52 : 16, rows, cols);
  return {at, rows.lo, cols.lo, cols.hi - cols.lo + 1, stride};
}

// The accumulated flow at point (px, py) (Add: FP16 sums of each block, multiplied by its Resize's scale);
// ax, ay: the last block's axes, which the mask and the attributes read.
template <int K, bool Fixed = false>
__device__ __forceinline__ void flow_at(const FusedGlueParams& p, const warp::Staged (&src)[K], int px,
                                        int py, float (&fl)[4], warp::Axis& ax, warp::Axis& ay) {
#pragma unroll
  for (int j = 0; j < K; ++j) {
    const FusedFlowSource& f = p.source[j];
    float scale = static_cast<float>(f.scale);
    if constexpr (Fixed) scale = static_cast<float>(last_scales<K>(j));
    const float inv = 1.0F / scale;
    ax = warp::coarse_axis(px, inv, 2 * f.width);
    ay = warp::coarse_axis(py, inv, 2 * f.height);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float r = z_enlarge(src[j], k, ax, ay) * scale;
      fl[k] = j == 0 ? r : warp::rounded(fl[k] + r);
    }
  }
}

// Channels 0 to 13: the warp of the two images (3 channels each) and of their encodings (4 channels each).
__device__ __forceinline__ void warped(const FusedGlueParams& p, int px, int py, const float (&fl)[4],
                                       float (&v)[28]) {
  const std::size_t plane = static_cast<std::size_t>(p.height) * static_cast<std::size_t>(p.width);
  const auto* input = static_cast<const __half*>(p.input);
  const warp::Bounds whole{0, 0, p.width, p.height};
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const warp::Tap tap = warp::tap_at(px, py, fl[2 * n], fl[2 * n + 1], whole);
    const auto* encode = static_cast<const __half*>(n == 0 ? p.encode : p.encode_b);
#pragma unroll
    for (int ch = 0; ch < 7; ++ch) {
      const __half* from = ch < 3 ? input + static_cast<std::size_t>(3 * n + ch) * plane
                                  : encode + static_cast<std::size_t>(ch - 3) * plane;
      v[ch < 3 ? 3 * n + ch : 6 + 4 * n + ch - 3] = warp::rounded(warp::bilinear(from, tap, p.width));
    }
  }
}

__device__ __forceinline__ void warped_hwc4(const FusedGlueParams& p, int px, int py, const float (&fl)[4],
                                            float (&v)[28]) {
  const std::size_t plane = static_cast<std::size_t>(p.height) * p.width;
  const auto* input = static_cast<const __half*>(p.input);
  const warp::Bounds bounds{0, 0, p.width, p.height};
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const warp::Tap tap = warp::tap_at(px, py, fl[2 * n], fl[2 * n + 1], bounds);
#pragma unroll
    for (int ch = 0; ch < 3; ++ch)
      v[3 * n + ch] = warp::rounded(warp::bilinear(input + (3 * n + ch) * plane, tap, p.width));
    const auto* image = static_cast<const uint2*>(n == 0 ? p.encode : p.encode_b);
    const int r0 = tap.y0 * p.width, r1 = tap.y1 * p.width;
    const uint2 a = image[r0 + tap.x0], b = image[r0 + tap.x1];
    const uint2 d = image[r1 + tap.x0], e = image[r1 + tap.x1];
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
      auto channel = [ch](uint2 t) {
        const std::uint32_t word = ch < 2 ? t.x : t.y;
        return __half2float(__ushort_as_half(static_cast<unsigned short>(word >> ((ch & 1) * 16))));
      };
      const float aa = channel(a), bb = channel(b), dd = channel(d), ee = channel(e);
      v[6 + 4 * n + ch] = warp::rounded((aa * (1.F - tap.wx) + bb * tap.wx) * (1.F - tap.wy) +
                                        (dd * (1.F - tap.wx) + ee * tap.wx) * tap.wy);
    }
  }
}

template <bool Packed>
__device__ __forceinline__ void warp_images(const FusedGlueParams& p, int x, int y, const float (&flow)[4],
                                            float (&values)[28]) {
  if constexpr (Packed)
    warped_hwc4(p, x, y, flow, values);
  else
    warped(p, x, y, flow, values);
}

// The instant, at element 0 of plane 6 of the input: channel 14.
__device__ __forceinline__ float instant(const FusedGlueParams& p) {
  const std::size_t plane = static_cast<std::size_t>(p.height) * static_cast<std::size_t>(p.width);
  return __half2float(static_cast<const __half*>(p.input)[6 * plane]);
}

// The 28 channels of X at the full-resolution point (px, py) of an input reduced by a factor d: warps,
// instant, mask and attributes of the last block (channels 15 to 23), accumulated flow × (1/d).
template <int K, bool Packed>
__device__ __forceinline__ void values(const FusedGlueParams& p, const warp::Staged (&src)[K], int px, int py,
                                       int d, float (&v)[28]) {
  float fl[4];
  warp::Axis ax{};
  warp::Axis ay{};
  flow_at<K>(p, src, px, py, fl, ax, ay);
  warp_images<Packed>(p, px, py, fl, v);
  v[14] = instant(p);
#pragma unroll
  for (int k = 0; k < 9; ++k) v[15 + k] = z_enlarge(src[K - 1], 4 + k, ax, ay);
  const float flow_scale = 1.0F / static_cast<float>(d);
#pragma unroll
  for (int k = 0; k < 4; ++k) v[24 + k] = warp::rounded(fl[k] * flow_scale);
}

}  // namespace kirari::gpu::cuda::glue

// --- End of the network ---

// The end of fused RIFE at a full-resolution point (nets/rife/kernels.h): the last block's flow added to the
// accumulated flow, then the image (warp of the two images, sigmoid mask, blend) or the final flow and the
// mask. Shared by the end (fused_finish, nets/rife/fused_kernels.cu) and by the last layer of the last block
// of the native RIFE, which does it in its epilogue without writing Y (nets/rife/finish.cu): the same
// functions, hence the same roundings.

namespace kirari::gpu::cuda::finish {

// The accumulated flow at pixel i: a grouped 8-byte read in compact form or in channels 24 to 27 of X's pixel
// (HWC8), or four reads in planes of plane elements.
__device__ __forceinline__ void accumulated(const FusedFinishParams& p, std::size_t i, std::size_t plane,
                                            float (&acc)[4]) {
  const auto* last_x = static_cast<const __half*>(p.x_last);
  if (p.x_pitch > 0) {
    const int first = p.x_pitch == kRifeCompactFlowPitch ? 0 : 24;
    const uint2 word =
        *reinterpret_cast<const uint2*>(last_x + i * static_cast<std::size_t>(p.x_pitch) + first);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&word.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&word.y));
    acc[0] = a.x;
    acc[1] = a.y;
    acc[2] = b.x;
    acc[3] = b.y;
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) acc[k] = __half2float(last_x[static_cast<std::size_t>(24 + k) * plane + i]);
  }
}

// The end at point (x, y), pixel i of a plane of plane elements: acc the accumulated flow, z the five
// channels of the last block's Z at this point (its flow, then the mask before the sigmoid).
__device__ __forceinline__ void at(const FusedFinishParams& p, int x, int y, std::size_t i, std::size_t plane,
                                   const float (&acc)[4], const float (&z)[5]) {
  using warp::rounded;
  float fl[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) fl[k] = rounded(acc[k] + z[k]);
  const float sig = rounded(1.0F / (1.0F + __expf(-z[4])));
  if (p.image == nullptr) {  // motion variant: the final flow and the mask
    auto* flow = static_cast<__half*>(p.flow);
    auto* out_mask = static_cast<__half*>(p.mask);
#pragma unroll
    for (int k = 0; k < 4; ++k) flow[static_cast<std::size_t>(k) * plane + i] = __float2half_rn(fl[k]);
    out_mask[i] = __float2half_rn(sig);
    return;
  }
  const auto* input = static_cast<const __half*>(p.input);
  float warped[2][3];
  const warp::Bounds window{p.window_left, p.window_top, p.window_left + p.window_width,
                            p.window_top + p.window_height};
#pragma unroll
  for (int n = 0; n < 2; ++n) {
    const warp::Tap tap = warp::tap_at(x, y, fl[2 * n], fl[2 * n + 1], window);
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
      const __half* source = input + static_cast<std::size_t>(3 * n + ch) * plane;
      warped[n][ch] = rounded(p.cubic != 0 ? warp::catmull_rom(source, tap, p.width, window)
                                           : warp::bilinear(source, tap, p.width));
    }
  }
  const float rest = rounded(1.0F - sig);
  auto* image = static_cast<__half*>(p.image);
#pragma unroll
  for (int ch = 0; ch < 3; ++ch)
    image[static_cast<std::size_t>(ch) * plane + i] =
        __float2half_rn(rounded(warped[0][ch] * sig) + rounded(warped[1][ch] * rest));
}

}  // namespace kirari::gpu::cuda::finish
