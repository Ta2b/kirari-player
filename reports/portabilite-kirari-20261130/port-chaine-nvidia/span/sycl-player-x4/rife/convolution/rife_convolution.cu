// SPDX-License-Identifier: MPL-2.0
// Convolutions de référence RIFE B2, sur les rangements de poids des artefacts Kirari.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

struct Shape {
  unsigned channels, height, width, layout, pitch;
};

struct Conv {
  Shape input, output, residual;
  unsigned ky, kx, sy, sx, pad_y, pad_x, split, shuffle, residual_active, matrix_chunk, matrix_halo,
      bias_first;
  float negative_slope;
};

struct Reduce {
  Shape output, residual;
  unsigned split, residual_active, shuffle;
  float negative_slope;
};

static_assert(sizeof(Conv) == 28 * sizeof(unsigned));
static_assert(sizeof(Reduce) == 14 * sizeof(unsigned));

__device__ unsigned address(Shape s, unsigned c, unsigned y, unsigned x) {
  if (s.layout == 0) return (c * s.height + y) * s.width + x;
  return (y * s.width + x) * s.pitch + c;
}

__device__ unsigned destination_index(Shape s, unsigned c, unsigned y, unsigned x, unsigned block) {
  if (block == 1) return address(s, c, y, x);
  s.channels /= block * block;
  s.height *= block;
  s.width *= block;
  const unsigned cell = c / s.channels;
  return address(s, c % s.channels, y * block + cell / block, x * block + cell % block);
}

__device__ float to_float(float value) {
  return value;
}

__device__ float to_float(std::uint16_t bits) {
  return __half2float(__ushort_as_half(bits));
}

__device__ std::uint16_t to_f16(float value) {
  if (value > 65504.0F) value = 65504.0F;
  if (value < -65504.0F) value = -65504.0F;
  return __half_as_ushort(__float2half_rn(value));
}

__device__ float activate(float v, float slope) {
  return slope != 0.0F && v < 0.0F ? v * slope : v;
}

template <class Scalar>
__device__ float direct_sum(const Scalar* input, const float* weights, Conv p, unsigned c, unsigned y,
                            unsigned x, unsigned split) {
  constexpr unsigned lanes = 16;
  const unsigned channels = p.input.channels;
  const unsigned chunk = (channels + p.split * 8 - 1) / (p.split * 8) * 8;
  const unsigned begin = min(channels, split * chunk);
  const unsigned end = min(channels, begin + chunk);
  float sum = 0.0F;
  for (unsigned ky = 0; ky < p.ky; ++ky) {
    const int iy = static_cast<int>(y * p.sy + ky) - static_cast<int>(p.pad_y);
    if (iy < 0 || iy >= static_cast<int>(p.input.height)) continue;
    for (unsigned kx = 0; kx < p.kx; ++kx) {
      const int ix = static_cast<int>(x * p.sx + kx) - static_cast<int>(p.pad_x);
      if (ix < 0 || ix >= static_cast<int>(p.input.width)) continue;
      const unsigned row = (((c / lanes) * p.ky + ky) * p.kx + kx) * channels;
      for (unsigned ci = begin; ci < end; ++ci) {
        const float v =
            to_float(input[address(p.input, ci, static_cast<unsigned>(iy), static_cast<unsigned>(ix))]);
        sum += v * weights[(row + ci) * lanes + c % lanes];
      }
    }
  }
  return sum;
}

__global__ void conv32(const float* input, const float* weights, const float* bias, const float* residual,
                       float* output, Conv p) {
  const unsigned x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y;
  if (x >= p.output.width) return;
  const unsigned c = blockIdx.z / p.split, split = blockIdx.z % p.split;
  const float sum = direct_sum(input, weights, p, c, y, x, split);
  if (p.split > 1) {
    output[((split * p.output.channels + c) * p.output.height + y) * p.output.width + x] = sum;
    return;
  }
  float value = sum + bias[c];
  if (p.residual_active) value += residual[address(p.residual, c, y, x)];
  output[destination_index(p.output, c, y, x, p.shuffle)] = activate(value, p.negative_slope);
}

__global__ void conv16(const std::uint16_t* input, const float* weights, const float* bias,
                       std::uint16_t* output, Conv p) {
  const unsigned x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y, c = blockIdx.z;
  if (x >= p.output.width) return;
  output[address(p.output, c, y, x)] =
      to_f16(activate(direct_sum(input, weights, p, c, y, x, 0) + bias[c], p.negative_slope));
}

__global__ void matrix16(const std::uint16_t* input, const std::uint16_t* weights, const float* bias,
                         const std::uint16_t* residual, std::uint16_t* output, Conv p) {
  const unsigned x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y, c = blockIdx.z;
  if (x >= p.output.width) return;
  const unsigned packed_cin = (p.input.channels + 15) / 16 * 16;
  const unsigned chunks = packed_cin / p.matrix_chunk;
  const unsigned packed_cout = (p.output.channels + 15) / 16 * 16;
  const unsigned taps = p.ky * p.kx;
  float sum = p.bias_first ? bias[c] : 0.0F;
  for (unsigned stage = 0; stage < taps * chunks; ++stage) {
    const unsigned tap = p.matrix_halo ? stage % taps : stage / chunks;
    const unsigned chunk = p.matrix_halo ? stage / taps : stage % chunks;
    const int iy = static_cast<int>(y * p.sy + tap / p.kx) - static_cast<int>(p.pad_y);
    const int ix = static_cast<int>(x * p.sx + tap % p.kx) - static_cast<int>(p.pad_x);
    if (iy < 0 || iy >= static_cast<int>(p.input.height) || ix < 0 || ix >= static_cast<int>(p.input.width))
      continue;
    const unsigned start = chunk * p.matrix_chunk;
    const unsigned end = min(p.input.channels, start + p.matrix_chunk);
    for (unsigned ci = start; ci < end; ++ci) {
      const float v =
          to_float(input[address(p.input, ci, static_cast<unsigned>(iy), static_cast<unsigned>(ix))]);
      sum = fmaf(v, to_float(weights[(tap * packed_cin + ci) * packed_cout + c]), sum);
    }
  }
  float value = p.bias_first ? sum : sum + bias[c];
  if (p.residual_active) value += to_float(residual[address(p.residual, c, y, x)]);
  output[address(p.output, c, y, x)] = to_f16(activate(value, p.negative_slope));
}

__global__ void reduce32(const float* partial, const float* bias, const float* residual, float* output,
                         Reduce p) {
  const unsigned index = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
  const unsigned plane = p.output.height * p.output.width, elements = p.output.channels * plane;
  if (index >= elements) return;
  const unsigned c = index / plane, y = index / p.output.width % p.output.height, x = index % p.output.width;
  float sum = 0.0F;
  for (unsigned split = 0; split < p.split; ++split) sum += partial[split * elements + index];
  float value = sum + bias[c];
  if (p.residual_active) value += residual[address(p.residual, c, y, x)];
  output[destination_index(p.output, c, y, x, p.shuffle)] = activate(value, p.negative_slope);
}

void launch_conv32(const float* input, const float* weights, const float* bias, const float* residual,
                   float* output, Conv p, cudaStream_t stream) {
  const dim3 grid((p.output.width + 63) / 64, p.output.height, p.output.channels * p.split);
  conv32<<<grid, 64, 0, stream>>>(input, weights, bias, residual, output, p);
}

void launch_conv16(const std::uint16_t* input, const float* weights, const float* bias, std::uint16_t* output,
                   Conv p, cudaStream_t stream) {
  const dim3 grid((p.output.width + 63) / 64, p.output.height, p.output.channels);
  conv16<<<grid, 64, 0, stream>>>(input, weights, bias, output, p);
}

void launch_matrix16(const std::uint16_t* input, const std::uint16_t* weights, const float* bias,
                     const std::uint16_t* residual, std::uint16_t* output, Conv p, cudaStream_t stream) {
  const dim3 grid((p.output.width + 63) / 64, p.output.height, p.output.channels);
  matrix16<<<grid, 64, 0, stream>>>(input, weights, bias, residual, output, p);
}

void launch_reduce32(const float* partial, const float* bias, const float* residual, float* output, Reduce p,
                     unsigned gx, unsigned gy, cudaStream_t stream) {
  const dim3 grid(gx, gy, 1);
  reduce32<<<grid, 256, 0, stream>>>(partial, bias, residual, output, p);
}
