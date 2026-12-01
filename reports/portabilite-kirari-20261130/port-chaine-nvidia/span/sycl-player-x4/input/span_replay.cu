// SPDX-License-Identifier: MPL-2.0
// Rejeu scalaire de référence de la recette SPAN par bandes, en NCHW FP32.
#include <cuda_runtime.h>

enum class Operation : unsigned { Conv, Relu, Gate, Cat, Unpack, Copy, Pixel };

__device__ float convolve(const float* source, const float* weights, const float* bias, unsigned x,
                          unsigned y, unsigned co, unsigned width, unsigned height, unsigned inputs,
                          unsigned taps) {
  const unsigned plane = width * height;
  const int pad = static_cast<int>(taps / 2);
  float sum = bias[co];
  for (unsigned ci = 0; ci < inputs; ++ci) {
    for (unsigned ky = 0; ky < taps; ++ky) {
      const int sy = static_cast<int>(y + ky) - pad;
      if (sy < 0 || sy >= static_cast<int>(height)) continue;
      for (unsigned kx = 0; kx < taps; ++kx) {
        const int sx = static_cast<int>(x + kx) - pad;
        if (sx < 0 || sx >= static_cast<int>(width)) continue;
        const unsigned element = ci * plane + static_cast<unsigned>(sy) * width + static_cast<unsigned>(sx);
        const unsigned kernel = ((co * inputs + ci) * taps + ky) * taps + kx;
        sum = fmaf(source[element], weights[kernel], sum);
      }
    }
  }
  return sum;
}

__device__ float concatenate(const float* source, const float* weights, const float* bias, const float* aux0,
                             const float* aux1, const float* aux2, unsigned pixel, unsigned co,
                             unsigned plane) {
  float sum = bias[co];
  for (unsigned ci = 0; ci < 64; ++ci) {
    const unsigned element = ci * plane + pixel;
    const unsigned kernel = co * 256 + ci;
    sum = fmaf(source[element], weights[kernel], sum);
    sum = fmaf(aux0[element], weights[kernel + 64], sum);
    sum = fmaf(aux1[element], weights[kernel + 128], sum);
    sum = fmaf(aux2[element], weights[kernel + 192], sum);
  }
  return sum;
}

__global__ void span_replay(const float* source, const float* weights, const float* bias, float* destination,
                            const float* aux0, const float* aux1, const float* aux2, const unsigned* params,
                            unsigned width, unsigned height) {
  const unsigned group = blockIdx.y * gridDim.x + blockIdx.x;
  const unsigned index = group * blockDim.x + threadIdx.x;
  const auto operation = static_cast<Operation>(params[0]);
  const unsigned first = params[1];
  const unsigned rows = params[2] - first;
  const unsigned co = index / (rows * width);
  if (co >= params[4]) return;
  const unsigned x = index % width;
  const unsigned y = index / width % rows + first;
  const unsigned plane = width * height;
  const unsigned pixel = y * width + x;
  unsigned output_index = co * plane + pixel;
  float value;
  if (operation == Operation::Unpack) {
    const unsigned source_index = (co / 4) * plane * 4 + (2 * y + (co / 2) % 2) * 2 * width + 2 * x + co % 2;
    value = source[source_index];
  } else if (operation == Operation::Copy) {
    value = source[output_index];
  } else if (operation == Operation::Cat) {
    value = concatenate(source, weights, bias, aux0, aux1, aux2, pixel, co, plane);
  } else {
    value = convolve(source, weights, bias, x, y, co, width, height, params[3], params[5]);
    if (operation == Operation::Relu) value = fmaxf(value, 0.0F);
    if (operation == Operation::Gate) value = (source[output_index] + aux0[output_index]) * tanhf(value);
    if (operation == Operation::Pixel) {
      output_index = (co / 16) * plane * 16 + (4 * y + (co / 4) % 4) * 4 * width + 4 * x + co % 4;
    }
  }
  destination[output_index] = value;
}

void launch_span_replay(const float* source, const float* weights, const float* bias, float* destination,
                        const float* aux0, const float* aux1, const float* aux2, const unsigned* params,
                        unsigned width, unsigned height, unsigned groups_x, unsigned groups_y,
                        cudaStream_t stream) {
  const dim3 grid(groups_x, groups_y, 1);
  span_replay<<<grid, 64, 0, stream>>>(source, weights, bias, destination, aux0, aux1, aux2, params, width,
                                       height);
}
