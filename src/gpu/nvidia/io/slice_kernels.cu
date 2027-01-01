// Ingestion kernels of the CUDA backend (see slice_kernels.h).
#include <cuda_fp16.h>

#include "gpu/nvidia/io/deband_kernels.cuh"
#include "gpu/nvidia/io/pixel_kernels.cuh"
#include "gpu/nvidia/io/slice_kernels.h"

namespace kirari::gpu::cuda {
namespace {

constexpr int kBlock = 16;

__device__ float sample(const void* plane, std::size_t pitch, int x, int y, bool sixteen_bits) {
  const auto* row = static_cast<const unsigned char*>(plane) + static_cast<std::size_t>(y) * pitch;
  if (sixteen_bits) return static_cast<float>(reinterpret_cast<const unsigned short*>(row)[x]);
  return static_cast<float>(row[x]);
}

__device__ int clamp_index(int i, int n) {
  return i < 0 ? 0 : (i >= n ? n - 1 : i);
}

// Raw chroma code at the point (x, y) of its plane; c is 0 (Cb) or 1 (Cr). Interleaved: Cb and Cr alternate
// in chroma. Planar: Cb in chroma, Cr in chroma_v.
__device__ float chroma_code(const IngestParams& p, int x, int y, int c) {
  const bool planar = p.chroma_v != nullptr;
  const void* plane = planar && c == 1 ? p.chroma_v : p.chroma;
  return sample(plane, p.chroma_pitch, planar ? x : 2 * x + c, y, p.sixteen_bits);
}

// Horizontal chroma pass (resample_rows of the reference): column x of the luma, at row cy of the chroma
// plane. Loop not unrolled: the taps are read from the table.
__device__ float2 chroma_row(const IngestParams& p, int x, int cy) {
  const float* w = p.x_weights + static_cast<std::size_t>(x) * static_cast<std::size_t>(p.x_taps);
  const int first = p.x_start[x];
  float cb = 0.0F;
  float cr = 0.0F;
#pragma unroll 1
  for (int j = 0; j < p.x_taps; ++j) {
    const int cx = mirror_index(first + j, p.chroma_width);
    cb += w[j] * chroma_code(p, cx, cy, 0);
    cr += w[j] * chroma_code(p, cx, cy, 1);
  }
  return make_float2(cb, cr);
}

// Vertical pass at luma pixel (x, y), over the rows of ingest_chroma_rows (resample_columns of the
// reference).
__device__ float2 chroma_vertical(const IngestParams& p, int x, int y) {
  const float* w = p.y_weights + static_cast<std::size_t>(y) * static_cast<std::size_t>(p.y_taps);
  const int first = p.y_start[y];
  const auto* rows = reinterpret_cast<const float2*>(p.chroma_rows);
  float cb = 0.0F;
  float cr = 0.0F;
#pragma unroll 1
  for (int j = 0; j < p.y_taps; ++j) {
    const std::size_t row = static_cast<std::size_t>(mirror_index(first + j, p.chroma_height));
    const float2 v = rows[row * static_cast<std::size_t>(p.width) + static_cast<std::size_t>(x)];
    cb += w[j] * v.x;
    cr += w[j] * v.y;
  }
  return make_float2(cb, cr);
}

// Raw Cb and Cr at luma pixel (x, y): read at the point in 4:4:4, or where the debanding finds them ready
// (chroma_full); otherwise the last pass on the fly, horizontal in 4:2:2, vertical in 4:2:0.
__device__ float2 chroma_at(const IngestParams& p, int x, int y) {
  if (p.chroma_layout == kChroma444) return make_float2(chroma_code(p, x, y, 0), chroma_code(p, x, y, 1));
  if (p.chroma_full != nullptr)
    return reinterpret_cast<const float2*>(
        p.chroma_full)[static_cast<std::size_t>(y) * static_cast<std::size_t>(p.width) +
                       static_cast<std::size_t>(x)];
  return p.chroma_layout == kChroma422 ? chroma_row(p, x, y) : chroma_vertical(p, x, y);
}

// RGB of pixel (x, y) of the decoded image: the chroma upsampled in raw codes, then normalized and passed
// through the matrix (normalize and to_rgb of kernels/spec/color.h).
__device__ float3 rgb_at(const IngestParams& p, int x, int y) {
  const float luma = (sample(p.luma, p.luma_pitch, x, y, p.sixteen_bits) - p.yoff) / p.yscale;
  const float2 chroma = chroma_at(p, x, y);
  const float cb = (chroma.x - p.coff) / p.cscale;
  const float cr = (chroma.y - p.coff) / p.cscale;
  const float kg = 1.0F - p.kr - p.kb;
  return make_float3(luma + 2.0F * (1.0F - p.kr) * cr,
                     luma - (2.0F * p.kb * (1.0F - p.kb) * cb + 2.0F * p.kr * (1.0F - p.kr) * cr) / kg,
                     luma + 2.0F * (1.0F - p.kb) * cb);
}

// Horizontal pass of the chroma, once per frame before the other kernels: width × chroma_height Cb, Cr pairs
// in FP32 in chroma_rows.
__global__ void __launch_bounds__(kPixelThreads, kPixelBlocksPerSm) ingest_chroma_rows(IngestParams p) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int cy = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.width || cy >= p.chroma_height) return;
  const std::size_t at =
      static_cast<std::size_t>(cy) * static_cast<std::size_t>(p.width) + static_cast<std::size_t>(x);
  reinterpret_cast<float2*>(p.chroma_rows)[at] = chroma_row(p, x, cy);
}

// The vertical pass of the 4:2:0 chroma at the image's pixel, for debanding (chroma_full).
__global__ void __launch_bounds__(kPixelThreads, kPixelBlocksPerSm) ingest_chroma_cols(IngestParams p) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.width || y >= p.height) return;
  reinterpret_cast<float2*>(p.chroma_full)[static_cast<std::size_t>(y) * static_cast<std::size_t>(p.width) +
                                           static_cast<std::size_t>(x)] = chroma_vertical(p, x, y);
}

// Area mean of output pixel (x, y): the box [x·sx, (x+1)·sx) × [y·sy, (y+1)·sy) of the image, each source
// pixel weighted by its overlap (3 × 3 pixels at most at 1.5).
__device__ float3 area_at(const IngestParams& p, int x, int y) {
  const float sx = static_cast<float>(p.width) / static_cast<float>(p.out_width);
  const float sy = static_cast<float>(p.height) / static_cast<float>(p.out_height);
  const float x0 = static_cast<float>(x) * sx;
  const float y0 = static_cast<float>(y) * sy;
  const float x1 = x0 + sx;
  const float y1 = y0 + sy;
  const int last_x = min(static_cast<int>(ceilf(x1)), p.width);
  const int last_y = min(static_cast<int>(ceilf(y1)), p.height);
  float3 sum = make_float3(0.0F, 0.0F, 0.0F);
#pragma unroll 1
  for (int j = static_cast<int>(floorf(y0)); j < last_y; ++j) {
    const float wy = fminf(y1, static_cast<float>(j + 1)) - fmaxf(y0, static_cast<float>(j));
#pragma unroll 1
    for (int i = static_cast<int>(floorf(x0)); i < last_x; ++i) {
      const float w = wy * (fminf(x1, static_cast<float>(i + 1)) - fmaxf(x0, static_cast<float>(i)));
      const float3 c = rgb_at(p, i, j);
      sum.x += c.x * w;
      sum.y += c.y * w;
      sum.z += c.z * w;
    }
  }
  const float norm = 1.0F / (sx * sy);
  return make_float3(sum.x * norm, sum.y * norm, sum.z * norm);
}

// Reduction kernel at distance d (in output pixels): triangle (radius 1) or Mitchell-Netravali cubic B, C
// (radius 2).
__device__ float reduce_weight(const IngestParams& p, float d) {
  d = fabsf(d);
  if (p.reduce_kind == kReduceTriangle) return fmaxf(0.0F, 1.0F - d);
  if (p.reduce_kind == kReduceSpline36) {
    if (d < 1.0F) return ((13.0F / 11.0F * d - 453.0F / 209.0F) * d - 3.0F / 209.0F) * d + 1.0F;
    if (d < 2.0F) {
      d -= 1.0F;
      return ((-6.0F / 11.0F * d + 270.0F / 209.0F) * d - 156.0F / 209.0F) * d;
    }
    if (d < 3.0F) {
      d -= 2.0F;
      return ((1.0F / 11.0F * d - 45.0F / 209.0F) * d + 26.0F / 209.0F) * d;
    }
    return 0.0F;
  }
  const float b = p.reduce_b;
  const float c = p.reduce_c;
  if (d < 1.0F) {
    return ((12.0F - 9.0F * b - 6.0F * c) * d * d * d + (-18.0F + 12.0F * b + 6.0F * c) * d * d +
            (6.0F - 2.0F * b)) *
           (1.0F / 6.0F);
  }
  if (d < 2.0F) {
    return ((-b - 6.0F * c) * d * d * d + (6.0F * b + 30.0F * c) * d * d + (-12.0F * b - 48.0F * c) * d +
            (8.0F * b + 24.0F * c)) *
           (1.0F / 6.0F);
  }
  return 0.0F;
}

// Pixel (x, y) of the output tensor, in FP16.
__device__ void store_rgb(const IngestParams& p, int x, int y, float3 c) {
  const std::size_t plane = static_cast<std::size_t>(p.out_width) * static_cast<std::size_t>(p.out_height);
  const std::size_t i =
      static_cast<std::size_t>(y) * static_cast<std::size_t>(p.out_width) + static_cast<std::size_t>(x);
  auto* out = static_cast<__half*>(p.rgb);
  out[i] = __float2half_rn(c.x);
  out[plane + i] = __float2half_rn(c.y);
  out[2 * plane + i] = __float2half_rn(c.z);
}

// Taps of the stretched filter for output pixel o of an axis (in source pixels, out output pixels): each
// source pixel within radius × scale of the centre, like mpv's reduction.
struct Taps {
  int first = 0;
  int count = 0;
  float center = 0.0F;
  float scale = 1.0F;
};

__device__ Taps taps_for(const IngestParams& p, int o, int in, int out) {
  const float scale = static_cast<float>(in) / static_cast<float>(out);
  const float radius = p.reduce_kind == kReduceTriangle   ? 1.0F
                       : p.reduce_kind == kReduceSpline36 ? 3.0F
                                                          : 2.0F;
  const float center = (static_cast<float>(o) + 0.5F) * scale - 0.5F;
  int first = static_cast<int>(ceilf(center - radius * scale));
  int count = static_cast<int>(floorf(center + radius * scale)) - first + 1;
  // Beyond the cap (reduction of more than 21 times in Spline36), as many taps fewer on each side: the kernel
  // stays centred, the image does not shift.
  if (count > kMaxReduceTaps) {
    first += (count - kMaxReduceTaps) / 2;
    count = kMaxReduceTaps;
  }
  return Taps{.first = first, .count = count, .center = center, .scale = scale};
}

__device__ float tap_weight(const IngestParams& p, const Taps& t, int i) {
  return reduce_weight(p, (static_cast<float>(t.first + i) - t.center) / t.scale);
}

// First pass of the stretched filters: row y of the source, converted to RGB and filtered to out_width
// columns, normalized weights, repeated borders. Loops not unrolled: sm_120 would otherwise unroll the taps
// and spill past 64 registers.
__global__ void __launch_bounds__(kPixelThreads, kPixelBlocksPerSm) ingest_rows(IngestParams p) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.out_width || y >= p.height) return;
  const Taps t = taps_for(p, x, p.width, p.out_width);
  float3 line = make_float3(0.0F, 0.0F, 0.0F);
  float total = 0.0F;
#pragma unroll 1
  for (int i = 0; i < t.count; ++i) {
    const float w = tap_weight(p, t, i);
    total += w;
    if (w == 0.0F) continue;
    const float3 c = rgb_at(p, clamp_index(t.first + i, p.width), y);
    line.x += c.x * w;
    line.y += c.y * w;
    line.z += c.z * w;
  }
  const float norm = 1.0F / total;
  const std::size_t plane = static_cast<std::size_t>(p.out_width) * static_cast<std::size_t>(p.height);
  const std::size_t i =
      static_cast<std::size_t>(y) * static_cast<std::size_t>(p.out_width) + static_cast<std::size_t>(x);
  p.rows[i] = line.x * norm;
  p.rows[plane + i] = line.y * norm;
  p.rows[2 * plane + i] = line.z * norm;
}

// Second pass: column x of the filtered rows, filtered to out_height rows.
__global__ void __launch_bounds__(kPixelThreads, kPixelBlocksPerSm) ingest_columns(IngestParams p) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.out_width || y >= p.out_height) return;
  const Taps t = taps_for(p, y, p.height, p.out_height);
  const std::size_t in_plane = static_cast<std::size_t>(p.out_width) * static_cast<std::size_t>(p.height);
  float3 sum = make_float3(0.0F, 0.0F, 0.0F);
  float total = 0.0F;
#pragma unroll 1
  for (int j = 0; j < t.count; ++j) {
    const float w = tap_weight(p, t, j);
    if (w == 0.0F) continue;
    total += w;
    const float* row =
        p.rows +
        static_cast<std::size_t>(clamp_index(t.first + j, p.height)) * static_cast<std::size_t>(p.out_width) +
        x;
    sum.x += row[0] * w;
    sum.y += row[in_plane] * w;
    sum.z += row[2 * in_plane] * w;
  }
  const float norm = 1.0F / total;
  store_rgb(p, x, y, make_float3(sum.x * norm, sum.y * norm, sum.z * norm));
}

// Stretched reduction in one tiled pass: a block of 32 × 8 threads renders an output tile of kTileWidth ×
// kTileHeight. The source rows the tile needs are first filtered to its 32 columns in shared memory (FP32),
// then each thread draws two output pixels from them. Same taps, same sums in the same order and same
// normalization as ingest_rows then ingest_columns: same result, without the rows buffer and its round trip
// through global memory.
constexpr int kTileWidth = 32;
constexpr int kTileHeight = 16;
constexpr int kTileThreadsY = 8;

__global__ void __launch_bounds__(kTileWidth* kTileThreadsY) ingest_tiled(IngestParams p) {
  extern __shared__ float tile[];  // 3 planes of p.tile_rows × kTileWidth
  const int x0 = static_cast<int>(blockIdx.x) * kTileWidth;
  const int y0 = static_cast<int>(blockIdx.y) * kTileHeight;
  const int y_last = min(y0 + kTileHeight, p.out_height) - 1;
  const Taps top = taps_for(p, y0, p.height, p.out_height);
  const Taps bottom = taps_for(p, y_last, p.height, p.out_height);
  const int first_row = top.first;
  const int rows = min(bottom.first + bottom.count - first_row, p.tile_rows);
  const std::size_t tile_plane = static_cast<std::size_t>(p.tile_rows) * kTileWidth;
  const int thread = static_cast<int>(threadIdx.y) * kTileWidth + static_cast<int>(threadIdx.x);

  // 1. Source rows first_row… (repeated borders), filtered to the tile's columns x0….
#pragma unroll 1
  for (int k = thread; k < rows * kTileWidth; k += kTileWidth * kTileThreadsY) {
    const int r = k / kTileWidth;
    const int cx = k - r * kTileWidth;
    const int x = x0 + cx;
    if (x >= p.out_width) continue;
    const int y = clamp_index(first_row + r, p.height);
    const Taps t = taps_for(p, x, p.width, p.out_width);
    float3 line = make_float3(0.0F, 0.0F, 0.0F);
    float total = 0.0F;
#pragma unroll 1
    for (int i = 0; i < t.count; ++i) {
      const float w = tap_weight(p, t, i);
      total += w;
      if (w == 0.0F) continue;
      const float3 c = rgb_at(p, clamp_index(t.first + i, p.width), y);
      line.x += c.x * w;
      line.y += c.y * w;
      line.z += c.z * w;
    }
    const float norm = 1.0F / total;
    tile[k] = line.x * norm;
    tile[tile_plane + k] = line.y * norm;
    tile[2 * tile_plane + k] = line.z * norm;
  }
  __syncthreads();

  // 2. Each thread: column x0 + threadIdx.x, at output rows y0 + threadIdx.y and + 8.
  const int x = x0 + static_cast<int>(threadIdx.x);
  if (x >= p.out_width) return;
#pragma unroll 1
  for (int y = y0 + static_cast<int>(threadIdx.y); y <= y_last; y += kTileThreadsY) {
    const Taps t = taps_for(p, y, p.height, p.out_height);
    float3 sum = make_float3(0.0F, 0.0F, 0.0F);
    float total = 0.0F;
#pragma unroll 1
    for (int j = 0; j < t.count; ++j) {
      const float w = tap_weight(p, t, j);
      if (w == 0.0F) continue;
      total += w;
      const int r = t.first + j - first_row;
      if (r < 0 || r >= rows) continue;  // never: the tile covers the taps of its rows
      const std::size_t at = static_cast<std::size_t>(r) * kTileWidth + threadIdx.x;
      sum.x += tile[at] * w;
      sum.y += tile[tile_plane + at] * w;
      sum.z += tile[2 * tile_plane + at] * w;
    }
    const float norm = 1.0F / total;
    store_rgb(p, x, y, make_float3(sum.x * norm, sum.y * norm, sum.z * norm));
  }
}

// At the image's size: the conversion alone, the common case (registers of this path only).
__global__ void __launch_bounds__(kPixelThreads, kPixelBlocksPerSm) ingest(IngestParams p) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.out_width || y >= p.out_height) return;
  store_rgb(p, x, y, rgb_at(p, x, y));
}

// Single-pass fused 4:2:0 chroma resampling + YUV->RGB conversion in shared memory: eliminates the
// intermediate chroma_rows VRAM round-trip of ingest_chroma_rows + ingest on the common same-size path.
constexpr int kFusedW = 32;
constexpr int kFusedH = 16;
constexpr int kFusedTY = 8;
constexpr int kMaxFusedYTaps = 12;
constexpr int kMaxFusedCy = 24;

__global__ void __launch_bounds__(kFusedW* kFusedTY) ingest_420_fused(IngestParams p) {
  __shared__ float2 tile[kMaxFusedCy][kFusedW];
  __shared__ int cy_range[2];
  const int x0 = static_cast<int>(blockIdx.x) * kFusedW;
  const int y0 = static_cast<int>(blockIdx.y) * kFusedH;
  const int y_last = min(y0 + kFusedH, p.height) - 1;
  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  if (ty == 0 && tx < 16) {
    const int yr = min(y0 + tx, y_last);
    int lo = p.y_start[yr];
    int hi = lo;
#pragma unroll
    for (int m = 8; m >= 1; m >>= 1) {
      lo = min(lo, __shfl_xor_sync(0x0000ffffU, lo, m));
      hi = max(hi, __shfl_xor_sync(0x0000ffffU, hi, m));
    }
    if (tx == 0) {
      cy_range[0] = lo;
      cy_range[1] = hi + p.y_taps;
    }
  }
  __syncthreads();
  const int cy_first = cy_range[0];
  const int num_cy = min(cy_range[1] - cy_first, kMaxFusedCy);
  const int x = x0 + tx;
  if (x < p.width) {
    for (int r = ty; r < num_cy; r += kFusedTY) {
      tile[r][tx] = chroma_row(p, x, mirror_index(cy_first + r, p.chroma_height));
    }
  }
  __syncthreads();
  if (x >= p.width) return;
  const float kg = 1.0F - p.kr - p.kb;
  const float rc = 2.0F * (1.0F - p.kr);
  const float bc = 2.0F * (1.0F - p.kb);
  const float g_cb = (2.0F * p.kb * (1.0F - p.kb)) / kg;
  const float g_cr = (2.0F * p.kr * (1.0F - p.kr)) / kg;
#pragma unroll 1
  for (int y = y0 + ty; y <= y_last; y += kFusedTY) {
    const float* w = p.y_weights + static_cast<std::size_t>(y) * static_cast<std::size_t>(p.y_taps);
    const int base = p.y_start[y] - cy_first;
    float cb_raw = 0.0F;
    float cr_raw = 0.0F;
#pragma unroll 1
    for (int j = 0; j < p.y_taps; ++j) {
      const float2 v = tile[base + j][tx];
      cb_raw += w[j] * v.x;
      cr_raw += w[j] * v.y;
    }
    const float luma = (sample(p.luma, p.luma_pitch, x, y, p.sixteen_bits) - p.yoff) / p.yscale;
    const float cb = (cb_raw - p.coff) / p.cscale;
    const float cr = (cr_raw - p.coff) / p.cscale;
    store_rgb(p, x, y, make_float3(luma + rc * cr, luma - (g_cb * cb + g_cr * cr), luma + bc * cb));
  }
}

// At the image's size, debanded in the same pass: the five points of the debanding cross (deband_kernels.cuh)
// are converted here, rounded to FP16 as if they had been written by ingest then read back by deband; no more
// work buffer or second pass. Heavy kernel (5 rgb_at).
__global__ void __launch_bounds__(kPixelThreads, kHeavyBlocksPerSm) ingest_deband(IngestParams p) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.out_width || y >= p.out_height) return;
  const int2 o = deband_offset(x, y);
  const auto half_rgb = [&](int ox, int oy) {
    const float3 c = rgb_at(p, min(max(x + ox, 0), p.width - 1), min(max(y + oy, 0), p.height - 1));
    return make_float3(__half2float(__float2half_rn(c.x)), __half2float(__float2half_rn(c.y)),
                       __half2float(__float2half_rn(c.z)));
  };
  const float3 v = half_rgb(0, 0);
  const float3 a = half_rgb(o.x, o.y);
  const float3 b = half_rgb(-o.x, -o.y);
  const float3 d = half_rgb(-o.y, o.x);
  const float3 e = half_rgb(o.y, -o.x);
  store_rgb(p, x, y,
            make_float3(deband_rule(v.x, a.x, b.x, d.x, e.x), deband_rule(v.y, a.y, b.y, d.y, e.y),
                        deband_rule(v.z, a.z, b.z, d.z, e.z)));
}

// Area reduction, in one pass (3 × 3 source pixels at most at 1.5). Heavy kernel: sm_120 spilled 8 bytes
// under 64 registers.
__global__ void __launch_bounds__(kPixelThreads, kHeavyBlocksPerSm) ingest_area(IngestParams p) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.out_width || y >= p.out_height) return;
  store_rgb(p, x, y, area_at(p, x, y));
}

__device__ __forceinline__ void write_pixel(const WriteParams& p, int x, int y) {
  const std::size_t plane = static_cast<std::size_t>(p.width) * static_cast<std::size_t>(p.height);
  const std::size_t i =
      static_cast<std::size_t>(y) * static_cast<std::size_t>(p.width) + static_cast<std::size_t>(x);
  const auto* in = static_cast<const __half*>(p.rgb);
  store_ring(p.surface, x, y, in[i], in[plane + i], in[2 * plane + i]);
}

__global__ void __launch_bounds__(kPixelThreads, kPixelBlocksPerSm) write_rgba16(WriteParams p) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.width || y >= p.height) return;
  write_pixel(p, x, y);
}

__global__ void __launch_bounds__(kPixelThreads, kPixelBlocksPerSm)
    write_rgba16_untiled(WriteParams p, const std::uint32_t* core, int tile_w, int tile_h, int cols,
                         int rows) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.width || y >= p.height) return;
  const int tx = x / tile_w, ty = y / tile_h;
  if (tx < cols && ty < rows) {
    const auto t = static_cast<unsigned>(ty * cols + tx);
    if (((__ldg(core + (t >> 5U)) >> (t & 31U)) & 1U) != 0U) return;  // the tail wrote it
  }
  write_pixel(p, x, y);
}

__global__ void __launch_bounds__(kPixelThreads, kPixelBlocksPerSm) read_rgba16(ReadParams p) {
  const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
  if (x >= p.width || y >= p.height) return;
  const std::size_t plane = static_cast<std::size_t>(p.width) * static_cast<std::size_t>(p.height);
  const std::size_t i =
      static_cast<std::size_t>(y) * static_cast<std::size_t>(p.width) + static_cast<std::size_t>(x);
  ushort4 pixel{};
  surf2Dread(&pixel, p.surface, x * static_cast<int>(sizeof(ushort4)), y);
  auto* out = static_cast<__half*>(p.rgb);
  constexpr float kScale = 1.0F / 65535.0F;
  out[i] = __float2half_rn(__fmul_rn(static_cast<float>(pixel.x), kScale));
  out[plane + i] = __float2half_rn(__fmul_rn(static_cast<float>(pixel.y), kScale));
  out[2 * plane + i] = __float2half_rn(__fmul_rn(static_cast<float>(pixel.z), kScale));
}

dim3 grid_for(int width, int height) {
  return dim3(static_cast<unsigned>((width + kBlock - 1) / kBlock),
              static_cast<unsigned>((height + kBlock - 1) / kBlock));
}

// Source rows that a tile of kTileHeight output rows reads at most: its centres span (kTileHeight − 1) ×
// scale, plus the stretched radius on each side, plus the roundings (ceil, floor) and a margin for one-ulp
// differences between host and device.
int tile_rows_for(const IngestParams& p) {
  const double scale = static_cast<double>(p.height) / static_cast<double>(p.out_height);
  const double radius =
      p.reduce_kind == kReduceTriangle ? 1.0 : (p.reduce_kind == kReduceSpline36 ? 3.0 : 2.0);
  return static_cast<int>((kTileHeight - 1) * scale + 2.0 * radius * scale) + 4;
}

// Does the tiled pass fit in kMaxTileBytes of shared memory? Otherwise, the two passes.
constexpr std::size_t kMaxTileBytes = 40 * 1024;
std::size_t tile_bytes(const IngestParams& p) {
  return std::size_t{3} * static_cast<std::size_t>(tile_rows_for(p)) * kTileWidth * sizeof(float);
}

// The chroma before ingestion: its parameters checked, then the passes done ahead. In 4:2:0 its rows, always,
// and its columns when debanding reads them back; in 4:2:2, whose rows are the whole upsampling, only for
// debanding.
cudaError_t launch_chroma(const IngestParams& params, cudaStream_t stream) {
  const dim3 block(kBlock, kBlock);
  if (params.chroma_layout != kChroma444 &&
      (params.x_start == nullptr || params.x_weights == nullptr || params.x_taps < 1 ||
       params.chroma_width < 1 || params.chroma_height < 1))
    return cudaErrorInvalidValue;
  if (params.chroma_layout == kChroma444) return cudaSuccess;
  if (params.chroma_layout == kChroma422) {
    if (params.chroma_full == nullptr) return cudaSuccess;
    IngestParams rows = params;
    rows.chroma_rows = params.chroma_full;
    ingest_chroma_rows<<<grid_for(params.width, params.chroma_height), block, 0, stream>>>(rows);
    return cudaGetLastError();
  }
  if (params.y_start == nullptr || params.y_weights == nullptr || params.y_taps < 1 ||
      params.chroma_rows == nullptr)
    return cudaErrorInvalidValue;
  ingest_chroma_rows<<<grid_for(params.width, params.chroma_height), block, 0, stream>>>(params);
  if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
  if (params.chroma_full == nullptr) return cudaSuccess;
  ingest_chroma_cols<<<grid_for(params.width, params.height), block, 0, stream>>>(params);
  return cudaGetLastError();
}

}  // namespace

std::size_t chroma_rows_bytes(const IngestParams& params) {
  if (params.chroma_layout != kChroma420) return 0;
  return std::size_t{2} * static_cast<std::size_t>(params.width) *
         static_cast<std::size_t>(params.chroma_height) * sizeof(float);
}

std::size_t chroma_full_bytes(const IngestParams& params) {
  if (params.chroma_layout == kChroma444) return 0;
  return std::size_t{2} * static_cast<std::size_t>(params.width) * static_cast<std::size_t>(params.height) *
         sizeof(float);
}

std::size_t ingest_rows_bytes(const IngestParams& params) {
  const bool same = params.out_width == params.width && params.out_height == params.height;
  if (same || params.reduce_kind == kReduceArea) return 0;
  if (tile_bytes(params) <= kMaxTileBytes) return 0;  // tiled pass: no buffer
  return std::size_t{3} * static_cast<std::size_t>(params.out_width) *
         static_cast<std::size_t>(params.height) * sizeof(float);
}

cudaError_t launch_ingest(const IngestParams& given, cudaStream_t stream) {
  const dim3 block(kBlock, kBlock);
  // The whole chroma ahead only pays off at the five debanding points; elsewhere, its last pass is done at
  // the point.
  IngestParams params = given;
  const bool same = params.out_width == params.width && params.out_height == params.height;
  if (!params.deband || !same) params.chroma_full = nullptr;
  if (same && !params.deband && params.chroma_layout == kChroma420 && params.y_taps <= kMaxFusedYTaps &&
      params.chroma_height * 2 >= params.height - 1 && params.chroma_height * 2 <= params.height + 2) {
    if (params.x_start == nullptr || params.x_weights == nullptr || params.x_taps < 1 ||
        params.y_start == nullptr || params.y_weights == nullptr || params.y_taps < 1 ||
        params.chroma_width < 1 || params.chroma_height < 1)
      return cudaErrorInvalidValue;
    const dim3 tiles(static_cast<unsigned>((params.width + kFusedW - 1) / kFusedW),
                     static_cast<unsigned>((params.height + kFusedH - 1) / kFusedH));
    ingest_420_fused<<<tiles, dim3(kFusedW, kFusedTY), 0, stream>>>(params);
    return cudaGetLastError();
  }
  const dim3 out = grid_for(params.out_width, params.out_height);
  if (const cudaError_t e = launch_chroma(params, stream); e != cudaSuccess) return e;
  if (same) {
    if (params.deband) {
      ingest_deband<<<out, block, 0, stream>>>(params);
      return cudaGetLastError();
    }
    ingest<<<out, block, 0, stream>>>(params);
    return cudaGetLastError();
  }
  if (params.reduce_kind == kReduceArea) {
    ingest_area<<<out, block, 0, stream>>>(params);
    return cudaGetLastError();
  }
  if (tile_bytes(params) <= kMaxTileBytes) {
    IngestParams tiled = params;
    tiled.tile_rows = tile_rows_for(params);
    const dim3 tiles(static_cast<unsigned>((params.out_width + kTileWidth - 1) / kTileWidth),
                     static_cast<unsigned>((params.out_height + kTileHeight - 1) / kTileHeight));
    ingest_tiled<<<tiles, dim3(kTileWidth, kTileThreadsY), tile_bytes(params), stream>>>(tiled);
    return cudaGetLastError();
  }
  // Beyond (reduction of more than ~4 times in Spline36): two passes through the rows buffer.
  if (params.rows == nullptr) return cudaErrorInvalidValue;
  ingest_rows<<<grid_for(params.out_width, params.height), block, 0, stream>>>(params);
  if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) return e;
  ingest_columns<<<out, block, 0, stream>>>(params);
  return cudaGetLastError();
}

cudaError_t launch_write_rgba16_untiled(const WriteParams& params, const std::uint32_t* core, int tile_w,
                                        int tile_h, int cols, int rows, cudaStream_t stream) {
  if (core == nullptr || tile_w < 1 || tile_h < 1 || cols < 1 || rows < 1) return cudaErrorInvalidValue;
  write_rgba16_untiled<<<grid_for(params.width, params.height), dim3(kBlock, kBlock), 0, stream>>>(
      params, core, tile_w, tile_h, cols, rows);
  return cudaGetLastError();
}

cudaError_t launch_write_rgba16(const WriteParams& params, cudaStream_t stream) {
  write_rgba16<<<grid_for(params.width, params.height), dim3(kBlock, kBlock), 0, stream>>>(params);
  return cudaGetLastError();
}

cudaError_t launch_read_rgba16(const ReadParams& params, cudaStream_t stream) {
  read_rgba16<<<grid_for(params.width, params.height), dim3(kBlock, kBlock), 0, stream>>>(params);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda
