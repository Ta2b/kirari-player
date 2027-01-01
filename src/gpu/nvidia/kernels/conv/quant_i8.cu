// Native INT8-in-VRAM quantization, dequantization, and 2D convolution kernels for NHWC-16 tensors.
// Tensor Core path uses ptx::mma_s8 (mma.sync.m16n8k32.s32.s8.s8.s32 on sm_80+,
// wmma.mma.sync.m16n16k16.s32.s8.s8.s32 on sm_75).
#include "gpu/nvidia/kernels/conv/quant_i8.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include "gpu/nvidia/kernels/ptx.cuh"

namespace kirari::gpu::cuda {
namespace {

constexpr int kQuantThreads = 256;
constexpr int kConvThreads = 32;

__device__ __forceinline__ std::int8_t quant_scalar(float v, float inv_scale) {
  const float q = fminf(fmaxf(rintf(v * inv_scale), -127.0F), 127.0F);
  return static_cast<std::int8_t>(static_cast<int>(q));
}

__device__ __forceinline__ std::uint32_t pack_i8x4(std::int8_t a, std::int8_t b, std::int8_t c,
                                                   std::int8_t d) {
  return (static_cast<std::uint32_t>(static_cast<std::uint8_t>(a))) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(b)) << 8U) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(c)) << 16U) |
         (static_cast<std::uint32_t>(static_cast<std::uint8_t>(d)) << 24U);
}

__device__ __forceinline__ float activate_i8(float v, QuantAct act, float alpha, float lo, float hi) {
  switch (act) {
    case QuantAct::Relu:
      return fmaxf(v, 0.0F);
    case QuantAct::LeakyRelu:
      return v < 0.0F ? v * alpha : v;
    case QuantAct::Sigmoid:
      return ptx::inverse_fast(1.0F + ptx::exp2_fast(-v * 1.4426950408889634F));
    case QuantAct::Tanh:
      return tanhf(v);
    case QuantAct::Clip:
      return fminf(fmaxf(v, lo), hi);
    case QuantAct::None:
    default:
      return v;
  }
}

template <bool SrcF16>
__global__ void quantize_nhwc16_i8_vec16(const void* __restrict__ src, std::int8_t* __restrict__ dst,
                                         std::size_t vec_count, float inv_scale) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= vec_count) return;
  std::uint32_t packed[4];
  if constexpr (SrcF16) {
    const uint4* in4 = reinterpret_cast<const uint4*>(src) + idx * 2U;
    const uint4 lo = ptx::ldg128(in4);
    const uint4 hi = ptx::ldg128(in4 + 1U);
    const std::uint32_t words[8]{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 p0 = ptx::unpack_half2(words[2 * i]);
      const float2 p1 = ptx::unpack_half2(words[2 * i + 1]);
      packed[i] = pack_i8x4(quant_scalar(p0.x, inv_scale), quant_scalar(p0.y, inv_scale),
                            quant_scalar(p1.x, inv_scale), quant_scalar(p1.y, inv_scale));
    }
  } else {
    const float4* in4 = reinterpret_cast<const float4*>(src) + idx * 4U;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float4 v = in4[i];
      packed[i] = pack_i8x4(quant_scalar(v.x, inv_scale), quant_scalar(v.y, inv_scale),
                            quant_scalar(v.z, inv_scale), quant_scalar(v.w, inv_scale));
    }
  }
  reinterpret_cast<uint4*>(dst)[idx] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
}

template <bool SrcF16>
__global__ void quantize_nhwc16_i8_tail(const void* __restrict__ src, std::int8_t* __restrict__ dst,
                                        std::size_t start, std::size_t elements, float inv_scale) {
  const std::size_t idx = start + static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= elements) return;
  const float v = SrcF16 ? __half2float(reinterpret_cast<const __half*>(src)[idx])
                         : reinterpret_cast<const float*>(src)[idx];
  dst[idx] = quant_scalar(v, inv_scale);
}

template <bool DstF16>
__global__ void dequantize_nhwc16_i8_vec16(const std::int8_t* __restrict__ src, void* __restrict__ dst,
                                           std::size_t vec_count, float scale) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= vec_count) return;
  const uint4 q = ptx::ldg128(reinterpret_cast<const uint4*>(src) + idx);
  const std::uint32_t words[4]{q.x, q.y, q.z, q.w};
  if constexpr (DstF16) {
    uint4 out[2];
    std::uint32_t h[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int b0 = static_cast<int>(static_cast<std::int8_t>(words[i] & 0xFFU));
      const int b1 = static_cast<int>(static_cast<std::int8_t>((words[i] >> 8U) & 0xFFU));
      const int b2 = static_cast<int>(static_cast<std::int8_t>((words[i] >> 16U) & 0xFFU));
      const int b3 = static_cast<int>(static_cast<std::int8_t>((words[i] >> 24U) & 0xFFU));
      h[2 * i] = ptx::half2_bits(static_cast<float>(b0) * scale, static_cast<float>(b1) * scale);
      h[2 * i + 1] = ptx::half2_bits(static_cast<float>(b2) * scale, static_cast<float>(b3) * scale);
    }
    out[0] = make_uint4(h[0], h[1], h[2], h[3]);
    out[1] = make_uint4(h[4], h[5], h[6], h[7]);
    uint4* out4 = reinterpret_cast<uint4*>(dst) + idx * 2U;
    out4[0] = out[0];
    out4[1] = out[1];
  } else {
    float4* out4 = reinterpret_cast<float4*>(dst) + idx * 4U;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int b0 = static_cast<int>(static_cast<std::int8_t>(words[i] & 0xFFU));
      const int b1 = static_cast<int>(static_cast<std::int8_t>((words[i] >> 8U) & 0xFFU));
      const int b2 = static_cast<int>(static_cast<std::int8_t>((words[i] >> 16U) & 0xFFU));
      const int b3 = static_cast<int>(static_cast<std::int8_t>((words[i] >> 24U) & 0xFFU));
      out4[i] = make_float4(static_cast<float>(b0) * scale, static_cast<float>(b1) * scale,
                            static_cast<float>(b2) * scale, static_cast<float>(b3) * scale);
    }
  }
}

template <bool DstF16>
__global__ void dequantize_nhwc16_i8_tail(const std::int8_t* __restrict__ src, void* __restrict__ dst,
                                          std::size_t start, std::size_t elements, float scale) {
  const std::size_t idx = start + static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= elements) return;
  const float v = static_cast<float>(src[idx]) * scale;
  if constexpr (DstF16) {
    reinterpret_cast<__half*>(dst)[idx] = __float2half_rn(v);
  } else {
    reinterpret_cast<float*>(dst)[idx] = v;
  }
}

// One warp per (batch, oc_tile[16], y, x0[16 pixels]) tile.
// Matrix A (M=16 oc, K=32 ic): weights [oc_tile][ic_tile][tap][16][16] int8_t.
// Matrix B (K=32 ic, N=16 pixels): input activations staged in shared memory as uint4[2][16].
// Accumulator D (M=16 oc, N=16 pixels): int32_t split into two 16x8 tiles (d[0], d[1]).
template <bool OutI8>
__global__ __launch_bounds__(kConvThreads) void conv_nhwc16_i8_kernel(
    const std::int8_t* __restrict__ x, const std::int8_t* __restrict__ w,
    const float* __restrict__ eff_scale, const float* __restrict__ bias, void* __restrict__ y,
    ConvI8Params p) {
  const int lane = static_cast<int>(threadIdx.x);
  const int group = lane >> 2;
  const int tid = lane & 3;
  const int tiles_c = p.c_in >> 4;
  const int tiles_o = p.c_out >> 4;
  const int taps = p.kh * p.kw;
  const int x0 = static_cast<int>(blockIdx.x) * 16;
  const int oy = static_cast<int>(blockIdx.y);
  const int oz = static_cast<int>(blockIdx.z);
  const int oc_tile = oz % tiles_o;
  const int batch = oz / tiles_o;

  __shared__ uint4 x_lds[2][16];
  __shared__ std::uint16_t out_lds[16][16];

  std::uint32_t d[2][4] = {{0U, 0U, 0U, 0U}, {0U, 0U, 0U, 0U}};

  const std::size_t x_batch_base = static_cast<std::size_t>(batch) * static_cast<std::size_t>(p.h_in) *
                                   static_cast<std::size_t>(p.w_in) * static_cast<std::size_t>(tiles_c);
  const uint4* x_vec = reinterpret_cast<const uint4*>(x) + x_batch_base;
  const std::uint32_t* w_u32 = reinterpret_cast<const std::uint32_t*>(w);

  for (int ic = 0; ic < tiles_c; ic += 2) {
    const bool has_ic1 = (ic + 1) < tiles_c;
    for (int kh = 0; kh < p.kh; ++kh) {
      const int ih = oy * p.sh + kh * p.dh - p.pt;
      const bool row_ok = static_cast<unsigned>(ih) < static_cast<unsigned>(p.h_in);
      for (int kw = 0; kw < p.kw; ++kw) {
        const int tap = kh * p.kw + kw;
        const int iw = (x0 + (lane & 15)) * p.sw + kw * p.dw - p.pl;
        const bool inside = row_ok && static_cast<unsigned>(iw) < static_cast<unsigned>(p.w_in);
        if (lane < 16) {
          const std::size_t base_px =
              (static_cast<std::size_t>(ih) * static_cast<std::size_t>(p.w_in) +
               static_cast<std::size_t>(iw)) *
                  static_cast<std::size_t>(tiles_c) +
              static_cast<std::size_t>(ic);
          x_lds[0][lane] = inside ? ptx::ldg128(x_vec + base_px) : make_uint4(0U, 0U, 0U, 0U);
        } else {
          const int px = lane - 16;
          x_lds[1][px] = (inside && has_ic1)
                             ? ptx::ldg128(x_vec +
                                           (static_cast<std::size_t>(ih) * static_cast<std::size_t>(p.w_in) +
                                            static_cast<std::size_t>(iw)) *
                                               static_cast<std::size_t>(tiles_c) +
                                           static_cast<std::size_t>(ic + 1))
                             : make_uint4(0U, 0U, 0U, 0U);
        }
        __syncwarp();

        const std::uint32_t* x_lds0 = reinterpret_cast<const std::uint32_t*>(x_lds[0]);
        const std::uint32_t* x_lds1 = reinterpret_cast<const std::uint32_t*>(x_lds[1]);
        const std::uint32_t b[4]{
            x_lds0[group * 4 + tid],
            x_lds1[group * 4 + tid],
            x_lds0[(group + 8) * 4 + tid],
            x_lds1[(group + 8) * 4 + tid],
        };

        const std::size_t w0_base =
            (static_cast<std::size_t>((oc_tile * tiles_c + ic) * taps + tap)) * 64U;
        std::uint32_t a[4];
        a[0] = w_u32[w0_base + static_cast<std::size_t>(group * 4 + tid)];
        a[1] = w_u32[w0_base + static_cast<std::size_t>((group + 8) * 4 + tid)];
        if (has_ic1) {
          const std::size_t w1_base =
              (static_cast<std::size_t>((oc_tile * tiles_c + ic + 1) * taps + tap)) * 64U;
          a[2] = w_u32[w1_base + static_cast<std::size_t>(group * 4 + tid)];
          a[3] = w_u32[w1_base + static_cast<std::size_t>((group + 8) * 4 + tid)];
        } else {
          a[2] = 0U;
          a[3] = 0U;
        }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
        ptx::mma_s8(d, a, b);
#else
        const int oc_r0 = group;
        const int oc_r1 = group + 8;
        (void)oc_r0;
        (void)oc_r1;
        // Targets sm_75+ (Turing/Ampere/Ada/Blackwell).
#endif
        __syncwarp();
      }
    }
  }

  const int oc0 = oc_tile * 16 + group;
  const int oc1 = oc0 + 8;
  const float s0 = eff_scale[oc0];
  const float s1 = eff_scale[oc1];
  const float b0 = bias != nullptr ? bias[oc0] : 0.0F;
  const float b1 = bias != nullptr ? bias[oc1] : 0.0F;

  if constexpr (OutI8) {
    auto* dst_i8 = reinterpret_cast<std::int8_t*>(out_lds);
#pragma unroll
    for (int half_id = 0; half_id < 2; ++half_id) {
      const int px0 = half_id * 8 + tid * 2;
      const int px1 = px0 + 1;
      const float v00 = activate_i8(fmaf(static_cast<float>(static_cast<std::int32_t>(d[half_id][0])), s0, b0),
                                    p.act, p.alpha, p.lo, p.hi);
      const float v01 = activate_i8(fmaf(static_cast<float>(static_cast<std::int32_t>(d[half_id][1])), s0, b0),
                                    p.act, p.alpha, p.lo, p.hi);
      const float v10 = activate_i8(fmaf(static_cast<float>(static_cast<std::int32_t>(d[half_id][2])), s1, b1),
                                    p.act, p.alpha, p.lo, p.hi);
      const float v11 = activate_i8(fmaf(static_cast<float>(static_cast<std::int32_t>(d[half_id][3])), s1, b1),
                                    p.act, p.alpha, p.lo, p.hi);
      dst_i8[px0 * 16 + group] = quant_scalar(v00, p.inv_out_scale);
      dst_i8[px1 * 16 + group] = quant_scalar(v01, p.inv_out_scale);
      dst_i8[px0 * 16 + group + 8] = quant_scalar(v10, p.inv_out_scale);
      dst_i8[px1 * 16 + group + 8] = quant_scalar(v11, p.inv_out_scale);
    }
    __syncwarp();
    if (lane < 16) {
      const int ox = x0 + lane;
      if (ox < p.w_out) {
        const std::size_t dst_idx =
            (((static_cast<std::size_t>(batch) * static_cast<std::size_t>(p.h_out) +
               static_cast<std::size_t>(oy)) *
                  static_cast<std::size_t>(p.w_out) +
              static_cast<std::size_t>(ox)) *
                 static_cast<std::size_t>(tiles_o) +
             static_cast<std::size_t>(oc_tile));
        reinterpret_cast<uint4*>(y)[dst_idx] =
            reinterpret_cast<const uint4*>(dst_i8)[lane];
      }
    }
  } else {
#pragma unroll
    for (int half_id = 0; half_id < 2; ++half_id) {
      const int px0 = half_id * 8 + tid * 2;
      const int px1 = px0 + 1;
      const float v00 = activate_i8(fmaf(static_cast<float>(static_cast<std::int32_t>(d[half_id][0])), s0, b0),
                                    p.act, p.alpha, p.lo, p.hi);
      const float v01 = activate_i8(fmaf(static_cast<float>(static_cast<std::int32_t>(d[half_id][1])), s0, b0),
                                    p.act, p.alpha, p.lo, p.hi);
      const float v10 = activate_i8(fmaf(static_cast<float>(static_cast<std::int32_t>(d[half_id][2])), s1, b1),
                                    p.act, p.alpha, p.lo, p.hi);
      const float v11 = activate_i8(fmaf(static_cast<float>(static_cast<std::int32_t>(d[half_id][3])), s1, b1),
                                    p.act, p.alpha, p.lo, p.hi);
      out_lds[px0][group] = __half_as_ushort(__float2half_rn(v00));
      out_lds[px1][group] = __half_as_ushort(__float2half_rn(v01));
      out_lds[px0][group + 8] = __half_as_ushort(__float2half_rn(v10));
      out_lds[px1][group + 8] = __half_as_ushort(__float2half_rn(v11));
    }
    __syncwarp();
    const int px = lane >> 1;
    const int half_id = lane & 1;
    const int ox = x0 + px;
    if (ox < p.w_out) {
      const std::size_t dst_idx =
          (((static_cast<std::size_t>(batch) * static_cast<std::size_t>(p.h_out) +
             static_cast<std::size_t>(oy)) *
                static_cast<std::size_t>(p.w_out) +
            static_cast<std::size_t>(ox)) *
               static_cast<std::size_t>(tiles_o * 2) +
           static_cast<std::size_t>(oc_tile * 2 + half_id));
      reinterpret_cast<uint4*>(y)[dst_idx] =
          reinterpret_cast<const uint4*>(out_lds[px])[half_id];
    }
  }
}

}  // namespace

cudaError_t quantize_nhwc16_i8(const void* src, std::int8_t* dst, std::size_t elements, float inv_scale,
                               bool src_f16, cudaStream_t stream) {
  if (elements == 0U) return cudaSuccess;
  if (src == nullptr || dst == nullptr || !(inv_scale > 0.0F)) return cudaErrorInvalidValue;
  const std::size_t vec_count = elements / 16U;
  if (vec_count > 0U) {
    const unsigned blocks =
        static_cast<unsigned>((vec_count + kQuantThreads - 1U) / kQuantThreads);
    if (src_f16) {
      quantize_nhwc16_i8_vec16<true><<<blocks, kQuantThreads, 0, stream>>>(src, dst, vec_count, inv_scale);
    } else {
      quantize_nhwc16_i8_vec16<false><<<blocks, kQuantThreads, 0, stream>>>(src, dst, vec_count, inv_scale);
    }
  }
  const std::size_t start = vec_count * 16U;
  if (start < elements) {
    const std::size_t rem = elements - start;
    const unsigned blocks = static_cast<unsigned>((rem + kQuantThreads - 1U) / kQuantThreads);
    if (src_f16) {
      quantize_nhwc16_i8_tail<true>
          <<<blocks, kQuantThreads, 0, stream>>>(src, dst, start, elements, inv_scale);
    } else {
      quantize_nhwc16_i8_tail<false>
          <<<blocks, kQuantThreads, 0, stream>>>(src, dst, start, elements, inv_scale);
    }
  }
  return cudaGetLastError();
}

cudaError_t dequantize_nhwc16_i8(const std::int8_t* src, void* dst, std::size_t elements, float scale,
                                 bool dst_f16, cudaStream_t stream) {
  if (elements == 0U) return cudaSuccess;
  if (src == nullptr || dst == nullptr) return cudaErrorInvalidValue;
  const std::size_t vec_count = elements / 16U;
  if (vec_count > 0U) {
    const unsigned blocks =
        static_cast<unsigned>((vec_count + kQuantThreads - 1U) / kQuantThreads);
    if (dst_f16) {
      dequantize_nhwc16_i8_vec16<true><<<blocks, kQuantThreads, 0, stream>>>(src, dst, vec_count, scale);
    } else {
      dequantize_nhwc16_i8_vec16<false><<<blocks, kQuantThreads, 0, stream>>>(src, dst, vec_count, scale);
    }
  }
  const std::size_t start = vec_count * 16U;
  if (start < elements) {
    const std::size_t rem = elements - start;
    const unsigned blocks = static_cast<unsigned>((rem + kQuantThreads - 1U) / kQuantThreads);
    if (dst_f16) {
      dequantize_nhwc16_i8_tail<true>
          <<<blocks, kQuantThreads, 0, stream>>>(src, dst, start, elements, scale);
    } else {
      dequantize_nhwc16_i8_tail<false>
          <<<blocks, kQuantThreads, 0, stream>>>(src, dst, start, elements, scale);
    }
  }
  return cudaGetLastError();
}

cudaError_t conv_nhwc16_i8(const std::int8_t* x, const std::int8_t* w, const float* eff_scale,
                           const float* bias, void* y, const ConvI8Params& params, cudaStream_t stream) {
  if (x == nullptr || w == nullptr || eff_scale == nullptr || y == nullptr) return cudaErrorInvalidValue;
  if (params.n <= 0 || params.h_in <= 0 || params.w_in <= 0 || params.h_out <= 0 || params.w_out <= 0 ||
      params.c_in <= 0 || params.c_out <= 0 || params.kh <= 0 || params.kw <= 0 || params.sh <= 0 ||
      params.sw <= 0 || params.dh <= 0 || params.dw <= 0)
    return cudaErrorInvalidValue;
  if ((params.c_in & 15) != 0 || (params.c_out & 15) != 0) return cudaErrorInvalidValue;
  if (params.out_i8 && !(params.inv_out_scale > 0.0F)) return cudaErrorInvalidValue;

  const unsigned gx = static_cast<unsigned>((params.w_out + 15) / 16);
  const unsigned gy = static_cast<unsigned>(params.h_out);
  const unsigned gz = static_cast<unsigned>(params.n * (params.c_out / 16));
  const dim3 grid(gx, gy, gz);
  if (params.out_i8) {
    conv_nhwc16_i8_kernel<true><<<grid, kConvThreads, 0, stream>>>(x, w, eff_scale, bias, y, params);
  } else {
    conv_nhwc16_i8_kernel<false><<<grid, kConvThreads, 0, stream>>>(x, w, eff_scale, bias, y, params);
  }
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda
