// SPDX-License-Identifier: MPL-2.0
// Liaisons du RIFE 4.25 B2 mouvement, selon les grilles ONNX du témoin Vulkan.
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

using HalfBits = std::uint16_t;

struct Entry {
  unsigned height, width, reduce, out_height, out_width;
};
struct Glue {
  unsigned height, width, reduce, out_height, out_width, flows, pad[2], yh[4], yw[4], scale[4];
};
struct Finish {
  unsigned height, width, y_height, y_width;
};
static_assert(sizeof(Entry) == 5 * sizeof(unsigned));
static_assert(sizeof(Glue) == 20 * sizeof(unsigned));
static_assert(sizeof(Finish) == 4 * sizeof(unsigned));

__device__ float to_float(float value) {
  return value;
}

__device__ float to_float(HalfBits bits) {
  return __half2float(__ushort_as_half(bits));
}

__device__ HalfBits bits(float value) {
  return __half_as_ushort(__float2half_rn(value));
}

template <bool Early>
__device__ float rounded(float value) {
  if constexpr (Early) return value;
  return to_float(bits(value));
}

__global__ void cast(const HalfBits* input, float* output, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) output[i] = to_float(input[i]);
}

__device__ float entry_at(const HalfBits* input, const float* encode, unsigned c, unsigned plane,
                          unsigned pixel) {
  if (c < 6) return to_float(input[c * plane + pixel]);
  if (c < 14) return encode[(c - 6) * plane + pixel];
  return to_float(input[6 * plane + pixel]);
}

__global__ void entry(const HalfBits* input, const float* encode, float* output, Entry p) {
  const unsigned ox = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned oy = blockIdx.y * blockDim.y + threadIdx.y;
  if (ox >= p.out_width || oy >= p.out_height) return;
  const unsigned origin = p.reduce / 2 - 1;
  const unsigned pixel = (p.reduce * oy + origin) * p.width + p.reduce * ox + origin;
  const unsigned plane = p.height * p.width;
  const unsigned out_plane = p.out_height * p.out_width;
  for (unsigned c = 0; c < 15; ++c) {
    const float v0 = entry_at(input, encode, c, plane, pixel);
    const float v1 = entry_at(input, encode, c, plane, pixel + 1);
    const float v2 = entry_at(input, encode, c, plane, pixel + p.width);
    const float v3 = entry_at(input, encode, c, plane, pixel + p.width + 1);
    output[c * out_plane + oy * p.out_width + ox] = (v0 + v1 + v2 + v3) * 0.25F;
  }
}

struct Sample {
  unsigned x0, x1, y0, y1;
  float wx, wy;
};

__device__ Sample sample(float x, float y, unsigned width, unsigned height) {
  x = fminf(fmaxf(x, 0.0F), static_cast<float>(width - 1));
  y = fminf(fmaxf(y, 0.0F), static_cast<float>(height - 1));
  const auto x0 = static_cast<unsigned>(x), y0 = static_cast<unsigned>(y);
  return {x0,
          min(x0 + 1U, width - 1U),
          y0,
          min(y0 + 1U, height - 1U),
          x - static_cast<float>(x0),
          y - static_cast<float>(y0)};
}

__device__ float mix4(float a, float b, float c, float d, Sample t) {
  const float top = a * (1.0F - t.wx) + b * t.wx;
  const float bottom = c * (1.0F - t.wx) + d * t.wx;
  return top * (1.0F - t.wy) + bottom * t.wy;
}

template <class Word>
__device__ float plane_tap(const Word* buffer, unsigned base, unsigned width, Sample t) {
  return mix4(to_float(buffer[base + t.y0 * width + t.x0]), to_float(buffer[base + t.y0 * width + t.x1]),
              to_float(buffer[base + t.y1 * width + t.x0]), to_float(buffer[base + t.y1 * width + t.x1]), t);
}

__device__ unsigned crd_index(unsigned c, unsigned y, unsigned x, unsigned width, unsigned height) {
  const unsigned channel = 4 * c + 2 * (y & 1) + (x & 1);
  return (channel * height + y / 2) * width + x / 2;
}

template <class Last>
__device__ float read_z(const float* y0, const float* y1, const float* y2, const Last* y3, Glue p, unsigned s,
                        unsigned c, unsigned y, unsigned x) {
  const unsigned i = crd_index(c, y, x, p.yw[s], p.yh[s]);
  if (s == 0) return y0[i];
  if (s == 1) return y1[i];
  if (s == 2) return y2[i];
  return to_float(y3[i]);
}

template <bool Early, class Last>
__device__ float enlarged(const float* y0, const float* y1, const float* y2, const Last* y3, Glue p,
                          unsigned s, unsigned c, unsigned x, unsigned y) {
  const float inv = 1.0F / static_cast<float>(p.scale[s]);
  const Sample t = sample((static_cast<float>(x) + 0.5F) * inv - 0.5F,
                          (static_cast<float>(y) + 0.5F) * inv - 0.5F, 2 * p.yw[s], 2 * p.yh[s]);
  const float a = read_z(y0, y1, y2, y3, p, s, c, t.y0, t.x0);
  const float b = read_z(y0, y1, y2, y3, p, s, c, t.y0, t.x1);
  const float d = read_z(y0, y1, y2, y3, p, s, c, t.y1, t.x0);
  const float e = read_z(y0, y1, y2, y3, p, s, c, t.y1, t.x1);
  return rounded<Early>(mix4(a, b, d, e, t));
}

template <bool Early, class Word>
__global__ void glue(const HalfBits* input, const float* encode, Word* output, const float* y0,
                     const float* y1, const float* y2, const Word* y3, Glue p) {
  const unsigned ox = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned oy = blockIdx.y * blockDim.y + threadIdx.y;
  if (ox >= p.out_width || oy >= p.out_height) return;
  const unsigned plane = p.height * p.width;
  const unsigned taps = p.reduce > 1 ? 2 : 1;
  const unsigned base = p.reduce > 1 ? p.reduce / 2 - 1 : 0;
  const float flow_scale = 1.0F / static_cast<float>(p.reduce);
  float acc[28]{};
  for (unsigned ty = 0; ty < taps; ++ty)
    for (unsigned tx = 0; tx < taps; ++tx) {
      const unsigned px = p.reduce * ox + base + tx, py = p.reduce * oy + base + ty;
      const unsigned i = py * p.width + px;
      float flow[4];
      for (unsigned k = 0; k < 4; ++k)
        flow[k] = enlarged<Early>(y0, y1, y2, y3, p, 0, k, px, py) * static_cast<float>(p.scale[0]);
      for (unsigned s = 1; s < p.flows; ++s)
        for (unsigned k = 0; k < 4; ++k)
          flow[k] = rounded<Early>(flow[k] + enlarged<Early>(y0, y1, y2, y3, p, s, k, px, py) *
                                                 static_cast<float>(p.scale[s]));
      for (unsigned n = 0; n < 2; ++n) {
        const float gx = to_float(input[7 * plane + i]) + flow[2 * n] * to_float(input[9 * plane + i]);
        const float gy = to_float(input[8 * plane + i]) + flow[2 * n + 1] * to_float(input[10 * plane + i]);
        const Sample t = sample((gx + 1.0F) * (static_cast<float>(p.width - 1) * 0.5F),
                                (gy + 1.0F) * (static_cast<float>(p.height - 1) * 0.5F), p.width, p.height);
        for (unsigned c = 0; c < 3; ++c)
          acc[3 * n + c] += rounded<Early>(plane_tap(input, (3 * n + c) * plane, p.width, t));
        for (unsigned c = 0; c < 4; ++c)
          acc[6 + 4 * n + c] += rounded<Early>(plane_tap(encode, (4 * n + c) * plane, p.width, t));
      }
      acc[14] += to_float(input[6 * plane + i]);
      for (unsigned k = 0; k < 9; ++k)
        acc[15 + k] += enlarged<Early>(y0, y1, y2, y3, p, p.flows - 1, 4 + k, px, py);
      for (unsigned k = 0; k < 4; ++k) acc[24 + k] += rounded<Early>(flow[k] * flow_scale);
    }
  const float norm = 1.0F / static_cast<float>(taps * taps);
  const unsigned out_plane = p.out_height * p.out_width;
  const unsigned i = oy * p.out_width + ox;
  for (unsigned c = 0; c < 28; ++c) {
    const float value = acc[c] * norm;
    if constexpr (Early)
      output[c * out_plane + i] = value;
    else
      output[c * out_plane + i] = bits(value);
  }
}

__global__ void finish(const HalfBits* x_last, const HalfBits* y_last, HalfBits* flow, HalfBits* mask,
                       Finish p) {
  const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= p.width || y >= p.height) return;
  const unsigned plane = p.height * p.width;
  const unsigned i = y * p.width + x;
  for (unsigned k = 0; k < 4; ++k) {
    const float fallback = to_float(x_last[(24 + k) * plane + i]);
    const float delta = to_float(y_last[crd_index(k, y, x, p.y_width, p.y_height)]);
    flow[k * plane + i] = bits(fallback + delta);
  }
  const float raw_mask = to_float(y_last[crd_index(4, y, x, p.y_width, p.y_height)]);
  mask[i] = bits(1.0F / (1.0F + expf(-raw_mask)));
}

void launch_cast(const HalfBits* input, float* output, unsigned count, cudaStream_t stream) {
  cast<<<(count + 255) / 256, 256, 0, stream>>>(input, output, count);
}

void launch_entry(const HalfBits* input, const float* encode, float* output, Entry p, cudaStream_t stream) {
  const dim3 grid((p.out_width + 15) / 16, (p.out_height + 15) / 16, 1);
  entry<<<grid, dim3(16, 16, 1), 0, stream>>>(input, encode, output, p);
}

void launch_early(const HalfBits* input, const float* encode, float* output, const float* y0, const float* y1,
                  const float* y2, const float* y3, Glue p, cudaStream_t stream) {
  const dim3 grid((p.out_width + 15) / 16, (p.out_height + 7) / 8, 1);
  glue<true><<<grid, dim3(16, 8, 1), 0, stream>>>(input, encode, output, y0, y1, y2, y3, p);
}

void launch_late(const HalfBits* input, const float* encode, HalfBits* output, const float* y0,
                 const float* y1, const float* y2, const HalfBits* y3, Glue p, cudaStream_t stream) {
  const dim3 grid((p.out_width + 15) / 16, (p.out_height + 7) / 8, 1);
  glue<false><<<grid, dim3(16, 8, 1), 0, stream>>>(input, encode, output, y0, y1, y2, y3, p);
}

void launch_finish(const HalfBits* x_last, const HalfBits* y_last, HalfBits* flow, HalfBits* mask, Finish p,
                   cudaStream_t stream) {
  const dim3 grid((p.width + 15) / 16, (p.height + 15) / 16, 1);
  finish<<<grid, dim3(16, 16, 1), 0, stream>>>(x_last, y_last, flow, mask, p);
}
