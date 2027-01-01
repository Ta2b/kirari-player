// Native INT8-in-VRAM quantization, dequantization, and 2D convolution on NHWC-16 tensors.
// Uses Tensor Core IMMA.16832.S8 on sm_80+ and WMMA.161616.S8 on sm_75 (via ptx::mma_s8).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace kirari::gpu::cuda {

enum class QuantAct : std::uint32_t {
  None = 0,
  Relu = 1,
  LeakyRelu = 2,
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

}  // namespace kirari::gpu::cuda
