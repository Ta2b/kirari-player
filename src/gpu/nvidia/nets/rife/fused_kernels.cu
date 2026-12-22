// Kernels of fused RIFE (see nets/rife/kernels.h), written on the warp library (warp.cuh).
//
// Layout of the 28 input channels of blocks 1 and following (that of the ONNX graph,
// kernels/spec/rife_fused.h):
//   0-2 warped image A, 3-5 warped image B, 6-9 warped encoding of A, 10-13 warped encoding of B, 14 instant,
//   15 mask, 16-23 attributes, 24-27 accumulated flow × (1/d).
// Block 0: 15 channels (images A, B, encodings of A and B, instant), all averaged without warp.
//
// The glue: each block of threads gathers once into shared memory the region of the outputs Y of the previous
// blocks that it reads (16 bytes at a time), then each thread enlarges the flows from there. Reduced (d ≥ 2),
// one thread per sampling point, the four points of an output in four neighbouring threads of the same warp,
// summed by register exchange: four times more threads than outputs, which keeps the card busy at small
// scales. Specialized by shape: full resolution or reduced, and number of flows (1 to 4).
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/kernels/warp/warp.cuh"
#include "gpu/nvidia/nets/rife/fused.cuh"
#include "gpu/nvidia/nets/rife/kernels.h"

namespace kirari::gpu::cuda {
namespace {

// The C values of a pixel of X, rounded to FP16, in planes or per pixel (pitch 0 or P). Per pixel, channels C
// to P - 1 are written as zero (the weights applied to these channels are zero, but a NaN left in memory
// would get through) and the pixel goes out in P / 8 writes of 16 bytes.
template <int C, int P>
__device__ __forceinline__ void store_x(__half* x, int pitch, std::size_t plane, std::size_t pixel,
                                        const float (&v)[C]) {
  if (pitch == 0) {
#pragma unroll
    for (int c = 0; c < C; ++c) x[static_cast<std::size_t>(c) * plane + pixel] = __float2half_rn(v[c]);
    return;
  }
  static_assert(P % 8 == 0 && P >= C, "P: multiple of 8, at least C");
  std::uint32_t word[P / 2];
#pragma unroll
  for (int i = 0; i < P / 2; ++i) {
    const __half2 pair = __floats2half2_rn(2 * i < C ? v[2 * i] : 0.0F, 2 * i + 1 < C ? v[2 * i + 1] : 0.0F);
    word[i] = *reinterpret_cast<const std::uint32_t*>(&pair);
  }
  auto* out = reinterpret_cast<uint4*>(x + pixel * P);
#pragma unroll
  for (int j = 0; j < P / 8; ++j)
    out[j] = make_uint4(word[4 * j], word[4 * j + 1], word[4 * j + 2], word[4 * j + 3]);
}

// Channels 8 q to 8 q + 7 of a pixel of X (28 channels, stride 32), padded with zeros: one 16-byte write. q
// is known to each thread; the unrolled loop keeps v in registers.
__device__ __forceinline__ void store_chunk(__half* x, std::size_t pixel, int q, const float (&v)[28]) {
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j != q) continue;
    std::uint32_t word[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int c = 8 * j + 2 * i;
      const __half2 pair = __floats2half2_rn(c < 28 ? v[c] : 0.0F, c + 1 < 28 ? v[c + 1] : 0.0F);
      word[i] = *reinterpret_cast<const std::uint32_t*>(&pair);
    }
    *reinterpret_cast<uint4*>(x + pixel * 32 + 8 * static_cast<std::size_t>(j)) =
        make_uint4(word[0], word[1], word[2], word[3]);
  }
}

// Block 0: 15 channels = 2 × 2 mean (or d × d centred) of the images, the encoding and the instant.
template <bool Packed>
__global__ void __launch_bounds__(256) fused_entry(FusedEntryParams p) {
  const int ox = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int oy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (ox >= p.out_width || oy >= p.out_height) return;
  const std::size_t plane = static_cast<std::size_t>(p.height) * static_cast<std::size_t>(p.width);
  const std::size_t out_plane =
      static_cast<std::size_t>(p.out_height) * static_cast<std::size_t>(p.out_width);
  const int base = p.reduce / 2 - 1;
  const int px = p.reduce * ox + base;
  const int py = p.reduce * oy + base;
  const std::size_t i00 =
      static_cast<std::size_t>(py) * static_cast<std::size_t>(p.width) + static_cast<std::size_t>(px);
  const auto* input = static_cast<const __half*>(p.input);
  const auto* encode = static_cast<const __half*>(p.encode);
  const auto* encode_b = static_cast<const __half*>(p.encode_b);
  const std::size_t w = static_cast<std::size_t>(p.width);
  float v[15];
#pragma unroll
  for (int c = 0; c < 15; ++c) {
    if constexpr (Packed) {
      if (c >= 6 && c < 14) {
        const __half* channels = c < 10 ? encode + c - 6 : encode_b + c - 10;
        v[c] = (__half2float(channels[4 * i00]) + __half2float(channels[4 * (i00 + 1)]) +
                __half2float(channels[4 * (i00 + w)]) + __half2float(channels[4 * (i00 + w + 1)])) *
               0.25F;
        continue;
      }
    }
    const __half* src = c < 6    ? input + static_cast<std::size_t>(c) * plane
                        : c < 10 ? encode + static_cast<std::size_t>(c - 6) * plane
                        : c < 14 ? encode_b + static_cast<std::size_t>(c - 10) * plane
                                 : input + 6 * plane;
    if (c == 14) {  // the instant: only element 0 of plane 6 is kept (rife_time)
      v[c] = __half2float(src[0]);
      continue;
    }
    v[c] = (__half2float(src[i00]) + __half2float(src[i00 + 1]) + __half2float(src[i00 + w]) +
            __half2float(src[i00 + w + 1])) *
           0.25F;
  }
  store_x<15, 16>(
      static_cast<__half*>(p.x), p.x_pitch, out_plane,
      static_cast<std::size_t>(oy) * static_cast<std::size_t>(p.out_width) + static_cast<std::size_t>(ox), v);
}

// The output tile of a block of 256 threads and the place reserved per source (in pixels of Y). A source of
// scale s ≥ d covers at most (width + 2) / 2 + 1 columns of Y and as many rows: 17 × 5 at full resolution, 10
// × 4 reduced (checked for d from 1 to 32 and s ≥ d); the margin covers the roundings.
template <bool Coarse>
struct GlueTile {
  static constexpr int kWidth = Coarse ? 16 : 32;
  static constexpr int kHeight = Coarse ? 4 : 8;
  static constexpr int kCapacity = Coarse ? 48 : 112;
};

// Gathers into stage the region of each Y that the full-resolution points px × py of a block of threads read;
// src[j] describes it. The caller synchronizes.
template <int K, int Capacity>
__device__ __forceinline__ void stage_sources(const FusedGlueParams& p, warp::Span px, warp::Span py,
                                              __half* stage, warp::Staged (&src)[K]) {  // NOLINT
  int offset = 0;
#pragma unroll
  for (int j = 0; j < K; ++j) {
    src[j] = glue::stage_source(p.source[j], j == K - 1, px, py, stage + offset);
    offset += (j == K - 1 ? glue::kLastStride : glue::kFlowStride) * Capacity;
  }
}

// __maxnreg__ rather than __launch_bounds__: nvcc 13 spilled 4 bytes at 48 registers (full resolution, one
// flow).
template <bool Coarse, int K, bool Packed>
__global__ void __maxnreg__(128) fused_glue(FusedGlueParams p) {
  using Tile = GlueTile<Coarse>;
  __shared__ __align__(16) __half stage[((K - 1) * glue::kFlowStride + glue::kLastStride) * Tile::kCapacity];
  const int d = Coarse ? p.reduce : 1;
  const int base = Coarse ? d / 2 - 1 : 0;
  const int last_tap = Coarse ? 1 : 0;
  const int bx = static_cast<int>(blockIdx.x) * Tile::kWidth;
  const int by = static_cast<int>(blockIdx.y) * Tile::kHeight;
  const int ex = min(bx + Tile::kWidth, p.out_width) - 1;
  const int ey = min(by + Tile::kHeight, p.out_height) - 1;

  // The gathering: the region of each Y that the block's full-resolution points read.
  warp::Staged src[K];  // NOLINT(modernize-avoid-c-arrays)
  stage_sources<K, Tile::kCapacity>(p, {d * bx + base, d * ex + base + last_tap},
                                    {d * by + base, d * ey + base + last_tap}, stage, src);
  __syncthreads();

  const int t = static_cast<int>(threadIdx.x);
  const int lane = t & 31;
  int ox = 0;
  int oy = 0;
  int tx = 0;
  int ty = 0;
  if constexpr (Coarse) {
    tx = lane & 1;
    ty = (lane >> 1) & 1;
    ox = bx + (lane >> 2) + 8 * ((t >> 5) & 1);
    oy = by + (t >> 6);
  } else {
    ox = bx + lane;
    oy = by + (t >> 5);
  }
  const bool active = ox <= ex && oy <= ey;
  if (!Coarse && !active) return;  // full resolution: no exchange between threads
  ox = min(ox, ex);                // reduced: a thread outside the image computes a valid point, without
                                   // writing it
  oy = min(oy, ey);
  const int px = d * ox + base + tx;
  const int py = d * oy + base + ty;

  float v[28];
  glue::values<K, Packed>(p, src, px, py, d, v);

  const std::size_t out_plane =
      static_cast<std::size_t>(p.out_height) * static_cast<std::size_t>(p.out_width);
  const std::size_t o =
      static_cast<std::size_t>(oy) * static_cast<std::size_t>(p.out_width) + static_cast<std::size_t>(ox);
  auto* x = static_cast<__half*>(p.x);
  if constexpr (Coarse) {
#pragma unroll
    for (int c = 0; c < 28; ++c) v[c] = ptx::quad_sum(v[c]) * 0.25F;
    if (!active) return;
    const int q = lane & 3;  // each of the output's four threads writes a quarter of it
    if (p.x_pitch > 0) {
      store_chunk(x, o, q, v);
    } else {
#pragma unroll
      for (int c = 0; c < 28; ++c)
        if ((c & 3) == q) x[static_cast<std::size_t>(c) * out_plane + o] = __float2half_rn(v[c]);
    }
  } else {
    store_x<28, 32>(x, p.x_pitch, out_plane, o, v);
  }
}

// End: last block's flow added; image (bilinear or Catmull-Rom warp, sigmoid mask, blend) or flow and mask
// (nets/rife/fused.cuh). Grouped reads: the 4 flow channels of x_last in 8 bytes, each channel of Z in 8
// bytes (its four parities), when the tensors are stored per pixel.
__global__ void __maxnreg__(128) fused_finish(FusedFinishParams p) {  // fused_glue's bound, on every target
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.width || y >= p.height) return;
  const std::size_t plane = static_cast<std::size_t>(p.height) * static_cast<std::size_t>(p.width);
  const std::size_t i =
      static_cast<std::size_t>(y) * static_cast<std::size_t>(p.width) + static_cast<std::size_t>(x);
  const auto* last_y = static_cast<const __half*>(p.y_last);

  float acc[4];
  finish::accumulated(p, i, plane, acc);
  const int parity = 2 * (y & 1) + (x & 1);
  const std::size_t y_pixel = static_cast<std::size_t>(y >> 1) * static_cast<std::size_t>(p.y_width) +
                              static_cast<std::size_t>(x >> 1);
  const std::size_t y_plane = static_cast<std::size_t>(p.y_height) * static_cast<std::size_t>(p.y_width);
  float z[5];
#pragma unroll
  for (int c = 0; c < 5; ++c) {
    if (p.y_pitch > 0) {
      const uint2 word =
          *reinterpret_cast<const uint2*>(last_y + y_pixel * static_cast<std::size_t>(p.y_pitch) + 4 * c);
      const std::uint32_t pair = (parity & 2) != 0 ? word.y : word.x;
      const __half2 h = *reinterpret_cast<const __half2*>(&pair);
      z[c] = __half2float((parity & 1) != 0 ? __high2half(h) : __low2half(h));
    } else {
      z[c] = __half2float(last_y[static_cast<std::size_t>(4 * c + parity) * y_plane + y_pixel]);
    }
  }
  finish::at(p, x, y, i, plane, acc, z);
}

dim3 grid_for(int width, int height, dim3 block) {
  return dim3((static_cast<unsigned>(width) + block.x - 1U) / block.x,
              (static_cast<unsigned>(height) + block.y - 1U) / block.y);
}

template <bool Coarse, int K>
void glue_launch(const FusedGlueParams& p, cudaStream_t stream) {
  using Tile = GlueTile<Coarse>;
  const dim3 grid((static_cast<unsigned>(p.out_width) + Tile::kWidth - 1U) / Tile::kWidth,
                  (static_cast<unsigned>(p.out_height) + Tile::kHeight - 1U) / Tile::kHeight);
  if (p.encode_hwc4)
    fused_glue<Coarse, K, true><<<grid, 256, 0, stream>>>(p);
  else
    fused_glue<Coarse, K, false><<<grid, 256, 0, stream>>>(p);
}

template <bool Coarse>
void glue_launch(const FusedGlueParams& p, cudaStream_t stream) {
  switch (p.flows) {
    case 1:
      glue_launch<Coarse, 1>(p, stream);
      break;
    case 2:
      glue_launch<Coarse, 2>(p, stream);
      break;
    case 3:
      glue_launch<Coarse, 3>(p, stream);
      break;
    default:
      glue_launch<Coarse, 4>(p, stream);
      break;
  }
}

}  // namespace

cudaError_t launch_fused_entry(const FusedEntryParams& params, cudaStream_t stream) {
  // The entry reads around a base d / 2 − 1: a power of two from 2 on, like the glue's reductions.
  const int d = params.reduce;
  if (d < 2 || (d & (d - 1)) != 0) return cudaErrorInvalidValue;
  const dim3 block(32, 8);
  const auto grid = grid_for(params.out_width, params.out_height, block);
  if (params.encode_hwc4)
    fused_entry<true><<<grid, block, 0, stream>>>(params);
  else
    fused_entry<false><<<grid, block, 0, stream>>>(params);
  return cudaGetLastError();
}

cudaError_t launch_fused_glue(const FusedGlueParams& params, cudaStream_t stream) {
  // Reduction: a power of two (base d / 2 − 1 and four points per output beyond 1).
  const int d = params.reduce;
  if (params.flows < 1 || params.flows > 4 || d < 1 || (d & (d - 1)) != 0) return cudaErrorInvalidValue;
  // The gathering's place assumes each source at least as coarse as the output (s ≥ d), which all split RIFEs
  // follow (decreasing reductions); otherwise refusal, and the whole RIFE takes over.
  for (int j = 0; j < params.flows; ++j) {
    const FusedFlowSource& f = params.source[j];
    if (f.scale < params.reduce || (f.pitch != 0 && f.pitch != 56)) return cudaErrorInvalidValue;
  }
  if (params.x_pitch != 0 && params.x_pitch != 32) return cudaErrorInvalidValue;
  if (params.reduce > 1) {
    glue_launch<true>(params, stream);
  } else {
    glue_launch<false>(params, stream);
  }
  return cudaGetLastError();
}

cudaError_t launch_fused_finish(const FusedFinishParams& params, cudaStream_t stream) {
  // For X, the grouped read also accepts the four contiguous channels of the native glue.
  if ((params.x_pitch != 0 && params.x_pitch != 32 && params.x_pitch != kRifeCompactFlowPitch) ||
      (params.y_pitch != 0 && params.y_pitch != 56))
    return cudaErrorInvalidValue;
  const dim3 block(32, 8);
  const FusedFinishParams p = with_window(params);
  fused_finish<<<grid_for(p.width, p.height, block), block, 0, stream>>>(p);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda
