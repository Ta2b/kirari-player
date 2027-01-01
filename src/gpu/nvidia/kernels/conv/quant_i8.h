// Native INT8-in-VRAM, dynamic INT8 (FP16 I/O), and Ada/Blackwell FP8 E4M3 (FP16 I/O) 2D convolutions on
// NHWC-16 tensors.
// - INT8 uses IMMA.16832.S8 on sm_80+ and WMMA.161616.S8 on sm_75 (via ptx::mma_s8).
// - FP8 E4M3 uses QMMA.16832.F16.E4M3 on sm_89+ (via ptx::mma_fp8_f16).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace kirari::gpu::cuda {

enum class QuantAct : std::uint32_t {
  None = 0,
  Relu = 1,
  LeakyRelu = 2,
  PRelu = 3,
  Sigmoid = 4,
  Tanh = 5,
  Clip = 6,
};

struct ConvI8Params {
  int n = 1;
  int h_in = 0;
  int w_in = 0;
  int h_out = 0;
  int w_out = 0;
  int c_in = 0;   // multiple of 16
  int c_out = 0;  // multiple of 16
  int kh = 3;
  int kw = 3;
  int sh = 1;
  int sw = 1;
  int dh = 1;
  int dw = 1;
  int pt = 1;
  int pl = 1;
  QuantAct act = QuantAct::None;
  float alpha = 0.0F;
  float lo = 0.0F;
  float hi = 0.0F;
  float inv_out_scale = 0.0F;
  bool out_i8 = true;
};

// Symmetric round-to-nearest-even quantization into int8_t clamped to [-127, 127].
// src holds elements halfs (src_f16 == true) or floats (src_f16 == false).
cudaError_t quantize_nhwc16_i8(const void* src, std::int8_t* dst, std::size_t elements, float inv_scale,
                               bool src_f16, cudaStream_t stream);

// Symmetric dequantization from int8_t into half (dst_f16 == true) or float (dst_f16 == false).
cudaError_t dequantize_nhwc16_i8(const std::int8_t* src, void* dst, std::size_t elements, float scale,
                                 bool dst_f16, cudaStream_t stream);

// Native INT8-in-VRAM 2D convolution on NHWC-16 tensors.
// x: [N][h_in][w_in][c_in] int8_t (c_in % 16 == 0).
// w: [c_out/16][c_in/16][kh*kw][16][16] int8_t (same tile layout as Vulkan net_conv_window_i8).
// eff_scale: [c_out] float (in_scale * weight_scale[oc]).
// bias: [c_out] float (may be nullptr).
// y: [N][h_out][w_out][c_out] int8_t (out_i8 == true) or half (out_i8 == false).
cudaError_t conv_nhwc16_i8(const std::int8_t* x, const std::int8_t* w, const float* eff_scale,
                           const float* bias, void* y, const ConvI8Params& params, cudaStream_t stream);

// Dynamic on-the-fly INT8 2D convolution on FP16 NHWC-16 tensors with row tiling and optional residual/PReLU.
// x, residual (optional), y: half NHWC-16 tensors.
// w: [c_out/16][c_in/16][kh*kw][16][16] int8_t.
// w_scale: [c_out] float (weight_scale[oc]).
// bias, slope (optional, for QuantAct::PRelu): [c_out] float.
cudaError_t conv_nhwc16_i8_f16(const void* x, const std::int8_t* w, const float* w_scale, const float* bias,
                               const void* residual, const float* slope, void* y, const ConvI8Params& params,
                               cudaStream_t stream);

// Dynamic on-the-fly FP8 E4M3 2D convolution on FP16 NHWC-16 tensors (Ada sm_89+ / Blackwell sm_120+).
// Returns cudaErrorNotSupported on devices older than sm_89.
// w: [c_out/16][c_in/16][kh*kw][16][16] e4m3 bytes (requires c_in % 32 == 0).
// w_scale: [c_out] float (optional, nullptr means 1.0F).
cudaError_t conv_nhwc16_fp8_f16(const void* x, const std::uint8_t* w, const float* w_scale, const float* bias,
                                const void* residual, const float* slope, void* y, const ConvI8Params& params,
                                cudaStream_t stream);

}  // namespace kirari::gpu::cuda
