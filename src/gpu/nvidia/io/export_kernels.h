// YUV output of the export through a CUDA sink (KernelOps::write_yuv; contract: kernels/ref rgb_to_yuv and
// kernels/spec/color.h): a planar FP16 RGB tensor converted to NV12 or P010 into a frame of NVENC's pool,
// without going through the ring or libplacebo.
//
// Two passes. The first follows the row: each thread converts the two pixels of a pair of columns, quantizes
// their luma and reduces Cb and Cr in width with the x table (Spline36 to half width, at the stream's siting)
// into rows, in FP32. The second reduces rows in height with the y table and quantizes the interleaved
// chroma. The neighbouring pixels read by the width reduction are converted again by each thread, from the L1
// cache: 12 taps of three FP16 per sample.
#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>

namespace kirari::gpu::cuda {

// Taps per sample at most (Spline36 in a 2:1 reduction: 12).
inline constexpr int kMaxYuvTaps = 16;

struct YuvWriteParams {
  const void* rgb = nullptr;  // 1 × 3 × height × width, FP16
  int width = 0;              // paires
  int height = 0;
  void* luma = nullptr;        // Y plane: width × height samples
  void* chroma = nullptr;      // interleaved CbCr plane: (width / 2) × (height / 2) pairs
  std::size_t luma_pitch = 0;  // octets
  std::size_t chroma_pitch = 0;
  bool ten_bit = false;  // P010 (10-bit codes << 6 on 16 bits); NV12 otherwise
  bool dither = false;   // 8 × 8 Bayer threshold (quantize_dithered); round to even otherwise
  // Matrix (coefficients) and format normalization (yuv_scale), quantization (quantizer).
  float kr = 0.2126F;
  float kb = 0.0722F;
  float yoff = 0.0F;
  float yscale = 1.0F;
  float coff = 0.0F;
  float cscale = 1.0F;
  float qdiv = 1.0F;
  float qmax = 255.0F;
  // ref::compute_weights tables in device memory: width → width / 2, height → height / 2.
  const int* x_start = nullptr;
  const float* x_weights = nullptr;  // (width / 2) × x_taps
  int x_taps = 0;
  const int* y_start = nullptr;
  const float* y_weights = nullptr;  // (height / 2) × y_taps
  int y_taps = 0;
  float2* rows = nullptr;  // (width / 2) × height Cb, Cr pairs reduced in width (yuv_rows_bytes)
};

std::size_t yuv_rows_bytes(int width, int height);

cudaError_t launch_write_yuv(const YuvWriteParams& params, cudaStream_t stream);

}  // namespace kirari::gpu::cuda
