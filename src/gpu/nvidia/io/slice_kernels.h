// CUDA kernels of the CUDA backend's ingestion: NV12, P010 or P016 (NVDEC linear memory), or planar YUV
// 4:2:0, 4:2:2 and 4:4:4 from software decoding uploaded by host_upload.h, to planar FP16 RGB, downscale
// included when the tensor is smaller than the frame (1080p to 720p, a single pass), and FP16 RGB write to an
// RGBA16 UNORM slot of the ring imported from Vulkan.
//
// The chroma follows the contract of kernels/spec/resample.h, like the Vulkan ingestion and
// kernels/ref/color.cpp: upsampled in raw codes, horizontal then vertical pass, with the requested filter
// (IngestSpec::chroma, Spline36 for the chain), with the offsets of chroma_shift_up and mirrored edges; the
// matrix is then applied point by point.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

#include "gpu/nvidia/io/ring_surface.h"

namespace kirari::gpu::cuda {

// Filter of the fused downscale (IngestParams::reduce_kind).
inline constexpr int kReduceArea = 0;
inline constexpr int kReduceTriangle = 1;
inline constexpr int kReduceCubic = 2;
inline constexpr int kReduceSpline36 = 3;
// Source pixels per axis at most for one output pixel (Spline36: 6 × the scale + 1, i.e. all its taps up to a
// 21× downscale; beyond that, removed as much on the left as on the right).
inline constexpr int kMaxReduceTaps = 128;

// Chroma of the source (IngestParams::chroma_layout).
inline constexpr int kChroma420 = 0;  // half width, half height
inline constexpr int kChroma422 = 1;  // half width, full height
inline constexpr int kChroma444 = 2;  // full: read at the point, without resampling

struct IngestParams {
  const void* luma = nullptr;      // Y plane
  const void* chroma = nullptr;    // interleaved CbCr plane, or Cb alone in planar 4:2:0
  const void* chroma_v = nullptr;  // Cr plane in planar 4:2:0 (software decoding); null: interleaved
  std::size_t luma_pitch = 0;      // bytes
  std::size_t chroma_pitch = 0;    // that of Cb and Cr in planar
  int width = 0;                   // decoded frame
  int height = 0;
  // Output tensor: the size of the frame, or smaller for a fused Area downscale (each output pixel averages
  // its source box, pixels converted to RGB one by one, weighted by their overlap; identical to converting
  // then downscaling, the operation being linear).
  int out_width = 0;
  int out_height = 0;
  // Filter of the downscale: Area (box), triangle (stretched bilinear) or cubic B, C (Mitchell-Netravali),
  // stretched to the scale of the downscale.
  int reduce_kind = kReduceArea;
  float reduce_b = 0.0F;
  float reduce_c = 0.0F;
  bool sixteen_bits = false;  // P010, P016, 10- or 16-bit YUV: 16-bit samples
  // Normalization and matrix (kernels/spec/color.h: yuv_scale, coefficients).
  float yoff = 0.0F;
  float yscale = 1.0F;
  float coff = 0.0F;
  float cscale = 1.0F;
  float kr = 0.2126F;
  float kb = 0.0722F;
  // Chroma: layout, size of its plane, and upsampling tables (kernels::ref::compute_weights, chroma_shift_up
  // offset included): for output i, x_taps weights x_weights[i × x_taps + j] of the points x_start[i] + j,
  // mirrored (mirror_index). FP32 sums from 0, j increasing, like the reference. x_* in 4:2:0 and 4:2:2, y_*
  // in 4:2:0 only.
  int chroma_layout = kChroma420;
  int chroma_width = 0;
  int chroma_height = 0;
  const int* x_start = nullptr;
  const float* x_weights = nullptr;
  int x_taps = 0;
  const int* y_start = nullptr;
  const float* y_weights = nullptr;
  int y_taps = 0;
  // 4:2:0: the horizontal pass, done once by ingest_chroma_rows before the other kernels (width ×
  // chroma_height Cb, Cr pairs in FP32, chroma_rows_bytes bytes); the vertical one is done when reading.
  float* chroma_rows = nullptr;
  // With debanding, 4:2:0 and 4:2:2: the chroma of the whole frame, its last pass done once too (width ×
  // height Cb, Cr pairs in FP32, chroma_full_bytes bytes); the five points of the cross read it back instead
  // of each redoing the filter (70 % of the debanding time in 4:2:0). launch_ingest only keeps it for this
  // path.
  float* chroma_full = nullptr;
  void* rgb = nullptr;  // 1 × 3 × height × width, FP16
  // Stretched filters (triangle, cubic, Spline36): two separable passes, the first converts and filters the
  // rows into rows (3 × height × out_width, FP32, ingest_rows_bytes bytes), the second filters the columns.
  // The taps per pixel go from nx × ny to nx + ny. A tiled pass (ingest_tiled) does both in shared memory
  // when the tile fits in 40 KB; rows only serves beyond that (downscale of more than ~4×).
  float* rows = nullptr;
  int tile_rows = 0;  // set by launch_ingest for the tiled pass
  // At the size of the frame only: debands in the same pass (ingest_deband). Downscaled, the frame still goes
  // through launch_deband (recomputing the downscale at the 5 points would cost ~5 passes).
  bool deband = false;
};

// Bytes of IngestParams::rows for these parameters; 0 without a separable filter (same size, Area).
std::size_t ingest_rows_bytes(const IngestParams& params);
// Bytes of IngestParams::chroma_rows: 2 × width × chroma_height × 4 in 4:2:0, 0 otherwise.
std::size_t chroma_rows_bytes(const IngestParams& params);
// Bytes of IngestParams::chroma_full: 2 × width × height × 4, 0 in 4:4:4.
std::size_t chroma_full_bytes(const IngestParams& params);

cudaError_t launch_ingest(const IngestParams& params, cudaStream_t stream);

struct WriteParams {
  const void* rgb = nullptr;  // 1 × 3 × height × width, FP16
  int width = 0;
  int height = 0;
  RingSurface surface{};  // ring slot (ring_surface.h); object 0: none
};

cudaError_t launch_write_rgba16(const WriteParams& params, cudaStream_t stream);
// write_rgba16 outside the computed tiles of the tiled SPAN: a pixel whose tile (tile_w × tile_h output
// pixels, cols × rows tiles, row by row) has its bit at 1 in core is already written by the tail.
cudaError_t launch_write_rgba16_untiled(const WriteParams& params, const std::uint32_t* core, int tile_w,
                                        int tile_h, int cols, int rows, cudaStream_t stream);

// The inverse: an RGBA16 slot read back into an FP16 RGB tensor (the grade before the warp,
// KernelOps::read_ring). Each code c returns c / 65535, rounded to FP16; alpha ignored.
struct ReadParams {
  void* rgb = nullptr;  // 1 × 3 × height × width, FP16
  int width = 0;
  int height = 0;
  cudaSurfaceObject_t surface = 0;
};

cudaError_t launch_read_rgba16(const ReadParams& params, cudaStream_t stream);

}  // namespace kirari::gpu::cuda
