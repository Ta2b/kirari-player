// SPDX-License-Identifier: MPL-2.0
// Référence scalaire des opérateurs ONNX. Aucun noyau natif du lecteur ici.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

struct Parameters {
  int batch, input_channels, input_height, input_width;
  int output_channels, output_height, output_width;
  int kernel_height, kernel_width, stride_y, stride_x;
  int dilation_y, dilation_x, pad_y, pad_x, groups;
  int transposed, with_bias, round_half;
};

__device__ float procedural_pixel(int index) {
  const std::uint32_t hash = static_cast<std::uint32_t>(index) * 2654435761U;
  return static_cast<float>(static_cast<int>(hash >> 24) - 128) * (1.0F / 256.0F);
}

__global__ void convolution(const float* pixels, const float* weights, const float* biases,
                            float* output, Parameters p, int start, int count) {
  const int lane = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (lane >= count)
    return;

  const int index = start + lane;
  const int x = index % p.output_width;
  const int y = (index / p.output_width) % p.output_height;
  const int channel = (index / (p.output_width * p.output_height)) % p.output_channels;
  const int batch = index / (p.output_width * p.output_height * p.output_channels);
  if (batch >= p.batch)
    return;
  const int ci_count = p.input_channels / p.groups;
  const int co_count = p.output_channels / p.groups;
  const int group = channel / co_count;
  float value = p.with_bias != 0 ? biases[channel] : 0.0F;
  for (int ci = 0; ci < ci_count; ++ci) {
    const int input_channel = group * ci_count + ci;
    for (int ky = 0; ky < p.kernel_height; ++ky) {
      int sy = y * p.stride_y + ky * p.dilation_y - p.pad_y;
      if (p.transposed != 0) {
        const int numerator = y + p.pad_y - ky * p.dilation_y;
        if (numerator < 0 || numerator % p.stride_y != 0)
          continue;
        sy = numerator / p.stride_y;
      }
      if (sy < 0 || sy >= p.input_height)
        continue;
      for (int kx = 0; kx < p.kernel_width; ++kx) {
        int sx = x * p.stride_x + kx * p.dilation_x - p.pad_x;
        if (p.transposed != 0) {
          const int numerator = x + p.pad_x - kx * p.dilation_x;
          if (numerator < 0 || numerator % p.stride_x != 0)
            continue;
          sx = numerator / p.stride_x;
        }
        if (sx < 0 || sx >= p.input_width)
          continue;
        const int input_index =
            ((batch * p.input_channels + input_channel) * p.input_height + sy)
            * p.input_width + sx;
        const int weight_channel = p.transposed != 0 ? input_channel * co_count + channel % co_count
                                                    : channel * ci_count + ci;
        const int weight_index = (weight_channel * p.kernel_height + ky) * p.kernel_width + kx;
        const float input = pixels != nullptr ? pixels[input_index] : procedural_pixel(input_index);
        value += input * weights[weight_index];
      }
    }
  }
  output[lane] = p.round_half != 0 ? __half2float(__float2half_rn(value)) : value;
}

void launch_convolution(const float* pixels, const float* weights, const float* biases,
                        float* output, Parameters p, int start, int count, cudaStream_t stream) {
  constexpr int lanes = 64;
  convolution<<<(count + lanes - 1) / lanes, lanes, 0, stream>>>(
      pixels, weights, biases, output, p, start, count);
}
