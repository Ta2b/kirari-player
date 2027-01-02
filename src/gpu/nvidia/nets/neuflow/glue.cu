// The kernels of the native NeuFlow that only move or mix a few values per cell (nets/neuflow/kernels.h).
#include <cstdint>
#include <cuda_fp16.h>
#include <math_constants.h>

#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/nets/gmflow/gelu.cuh"
#include "gpu/nvidia/nets/neuflow/kernels.h"
#include "onnx/neuflow.h"

namespace kirari::gpu::cuda::neuflow {
namespace {

using onnx::kNeuflowContext, onnx::kNeuflowFactor, onnx::kNeuflowFeatures, onnx::kNeuflowFold,
    onnx::kNeuflowTokens;

constexpr int kThreads = 256;
constexpr int kLanes = 32;

unsigned blocks_for(std::int64_t threads) {
  return static_cast<unsigned>((threads + kThreads - 1) / kThreads);
}

struct Both {
  const __half *first, *second;
  __device__ __forceinline__ const __half* operator[](int side) const { return side == 0 ? first : second; }
};
Both both(const std::array<const void*, 2>& from) {
  return {static_cast<const __half*>(from[0]), static_cast<const __half*>(from[1])};
}

// --- Images ---

// The mean of the side × side pixels at (y, x). side and width are even, x is aligned to side.
__device__ __forceinline__ float mean(const __half* plane, int width, int side, int y, int x) {
  float sum = 0.F;
  for (int j = 0; j < side; ++j)
    for (int i = 0; i < side; i += 2) {
      const float2 v = __half22float2(__ldg(reinterpret_cast<const __half2*>(plane + (y + j) * width + x + i)));
      sum += v.x + v.y;
    }
  return sum / static_cast<float>(side * side);
}

// A warp for each cell.
__global__ void cells_kernel(const __half* image, int height, int width, __half* pooled, __half* pixels) {
  const int thread = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
  const int cell = thread / kLanes, lane = thread % kLanes;
  if (cell >= height * width) return;
  const int w = width * kNeuflowFactor, plane = height * kNeuflowFactor * w;
  const int y = cell / width * kNeuflowFactor, x = cell % width * kNeuflowFactor;
  __half* const out = pixels + static_cast<std::int64_t>(cell) * onnx::kNeuflowCells8;
  for (int c = lane; c < onnx::kNeuflowCells8; c += kLanes) {
    const int pixel = c / 3;
    out[c] = __ldg(image + c % 3 * plane + (y + pixel / kNeuflowFactor) * w + x + pixel % kNeuflowFactor);
  }
  for (int c = lane; c < kPooled; c += kLanes) {
    float value = 0.F;
    if (c < onnx::kNeuflowCells4) {
      const int pixel = c / 3;
      value = mean(image + c % 3 * plane, w, 2, y + pixel / 4 * 2, x + pixel % 4 * 2);
    } else if (c < onnx::kNeuflowCells4 + onnx::kNeuflowCells2) {
      const int at = c - onnx::kNeuflowCells4, pixel = at / 3;
      value = mean(image + at % 3 * plane, w, 4, y + pixel / 2 * 4, x + pixel % 2 * 4);
    }
    pooled[static_cast<std::int64_t>(cell) * kPooled + c] = __float2half_rn(value);
  }
}

__global__ void coarse_cells_kernel(const __half* image, int height, int width, __half* coarse) {
  const int thread = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
  const int cell = thread / kLanes, lane = thread % kLanes;
  if (cell >= height * width) return;
  constexpr int kSide = 2 * kNeuflowFactor;
  const int w = width * kSide, plane = height * kSide * w;
  for (int c = lane; c < kCoarsePooled; c += kLanes) {
    float value = 0.F;
    if (c < onnx::kNeuflowCells2) {
      const int pixel = c / 3;
      value = mean(image + c % 3 * plane, w, kNeuflowFactor, (cell / width * 2 + pixel / 2) * kNeuflowFactor,
                   (cell % width * 2 + pixel % 2) * kNeuflowFactor);
    }
    coarse[static_cast<std::int64_t>(cell) * kCoarsePooled + c] = __float2half_rn(value);
  }
}

// By sixteen bytes. height × width: the cells of the sixteenth.
__global__ void fold_kernel(const uint4* fine, int height, int width, uint4* folded) {
  constexpr int kEights = kNeuflowTokens / 8;
  const int thread = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
  const int at = thread / kEights, eight = thread % kEights;
  if (at >= 4 * height * width) return;
  const int y = at / (2 * width), x = at % (2 * width);
  const int cell = y / 2 * width + x / 2, place = y % 2 * 2 + x % 2;
  folded[(static_cast<std::int64_t>(cell) * 4 + place) * kEights + eight] =
      __ldg(fine + static_cast<std::int64_t>(at) * kEights + eight);
}

// --- Attention ---

__global__ void tokens_kernel(Both coarse, int height, int width, __half2* tokens) {
  constexpr int kPairs = kNeuflowTokens / 2;
  const int thread = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
  const int image = static_cast<int>(blockIdx.y), cell = thread / kPairs, pair = thread % kPairs;
  if (cell >= height * width) return;
  const std::int64_t at = static_cast<std::int64_t>(cell) * kPairs + pair;
  const float row = static_cast<float>(cell / width) - .5F * static_cast<float>(height);
  const float column = static_cast<float>(cell % width) - .5F * static_cast<float>(width);
  tokens[static_cast<std::int64_t>(image) * height * width * kPairs + at] =
      pair + 1 == kPairs ? __floats2half2_rn(row, column)
                         : __ldg(reinterpret_cast<const __half2*>(coarse[image]) + at);
}

// A LayerNorm of 192 values, a warp for each token: the six of a lane.
constexpr int kMine = kNeuflowTokens / kLanes;
static_assert(kMine == 6);
struct Norm {
  const float *gain, *offset;
};
__device__ __forceinline__ void normalise(const __half* from, const Norm& norm, int lane,
                                          float (&out)[kMine]) {
  const auto* const pairs = reinterpret_cast<const std::uint32_t*>(from + lane * kMine);
  float sum = 0.F, square = 0.F;
#pragma unroll
  for (int p = 0; p < kMine / 2; ++p) {
    const float2 v = ptx::unpack_half2(__ldg(pairs + p));
    out[2 * p] = v.x;
    out[2 * p + 1] = v.y;
    sum += v.x + v.y;
  }
  const float centre = ptx::warp_sum(sum) * (1.F / static_cast<float>(kNeuflowTokens));
#pragma unroll
  for (int i = 0; i < kMine; ++i) {
    out[i] -= centre;
    square = fmaf(out[i], out[i], square);
  }
  const float inverse =
      ptx::rsqrt_fast(ptx::warp_sum(square) * (1.F / static_cast<float>(kNeuflowTokens)) + 1e-5F);
#pragma unroll
  for (int i = 0; i < kMine; ++i)
    out[i] = fmaf(out[i] * inverse, __ldg(norm.gain + lane * kMine + i), __ldg(norm.offset + lane * kMine + i));
}

__global__ void join_kernel(const __half* tokens, const __half* message, Norm norm, int count,
                            __half* joined) {
  const int thread = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
  const int token = thread / kLanes, lane = thread % kLanes;
  if (token >= count) return;
  const std::int64_t at = static_cast<std::int64_t>(token) * kNeuflowTokens;
  float values[kMine];
  normalise(message + at, norm, lane, values);
  const auto* const tok_pairs = reinterpret_cast<const std::uint32_t*>(tokens + at + lane * kMine);
  auto* const out_a = reinterpret_cast<std::uint32_t*>(joined + 2 * at + lane * kMine);
  auto* const out_b = reinterpret_cast<std::uint32_t*>(joined + 2 * at + kNeuflowTokens + lane * kMine);
#pragma unroll
  for (int p = 0; p < kMine / 2; ++p) {
    out_a[p] = __ldg(tok_pairs + p);
    out_b[p] = ptx::half2_bits(values[2 * p], values[2 * p + 1]);
  }
}

__global__ void add_kernel(const __half* update, Norm norm, int count, __half* tokens) {
  const int thread = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
  const int token = thread / kLanes, lane = thread % kLanes;
  if (token >= count) return;
  const std::int64_t at = static_cast<std::int64_t>(token) * kNeuflowTokens;
  float values[kMine];
  normalise(update + at, norm, lane, values);
  auto* const tok_pairs = reinterpret_cast<std::uint32_t*>(tokens + at + lane * kMine);
#pragma unroll
  for (int p = 0; p < kMine / 2; ++p) {
    const float2 cur = ptx::unpack_half2(tok_pairs[p]);
    tok_pairs[p] = ptx::half2_bits(cur.x + values[2 * p], cur.y + values[2 * p + 1]);
  }
}

__global__ void gelu_kernel(uint4* data, int quads) {
  const int at = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
  if (at >= quads) return;
  const uint4 v = data[at];
  data[at] = make_uint4(gmflow_mlp::gelu_half2(v.x), gmflow_mlp::gelu_half2(v.y), gmflow_mlp::gelu_half2(v.z),
                        gmflow_mlp::gelu_half2(v.w));
}

__global__ void leave_kernel(const __half* tokens, const float* scale, const float* shift, int count,
                             __half* context, __half* features) {
  const int thread = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
  const int token = thread / kLanes, lane = thread % kLanes;
  if (token >= count) return;
  for (int c = lane; c < kNeuflowTokens; c += kLanes) {
    const float value = fmaf(
        __half2float(__ldg(tokens + static_cast<std::int64_t>(token) * kNeuflowTokens + c)),
        __ldg(scale + c), __ldg(shift + c));
    if (c < kNeuflowContext)
      context[static_cast<std::int64_t>(token) * kNeuflowContext + c] = __float2half_rn(fmaxf(value, 0.F));
    else
      features[static_cast<std::int64_t>(token) * kNeuflowFeatures + c - kNeuflowContext] =
          __float2half_rn(value);
  }
}

// --- From a scale to the next ---

struct DescentParams {
  Both fine, last;
  const __half *features, *context;
  const float2* flow;
  __half *out_features, *out_context;
  float2* out_flow;
  int stride, height, width;  // of the eighth
};

// The correction that an iteration leaves behind its state.
__device__ __forceinline__ float2 corrected(float2 flow, const __half* last) {
  return make_float2(flow.x + __half2float(last[kNeuflowContext]),
                     flow.y + __half2float(last[kNeuflowContext + 1]));
}

__global__ void descend_kernel(DescentParams p) {
  const int thread = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
  const int side = static_cast<int>(blockIdx.y), cell = thread / kLanes, lane = thread % kLanes;
  const int cells = p.height * p.width;
  if (cell >= cells) return;
  const int below = cells / 4, from = cell / p.width / 2 * (p.width / 2) + cell % p.width / 2;
  const std::int64_t to = static_cast<std::int64_t>(side) * cells + cell,
                     coarse = static_cast<std::int64_t>(side) * below + from;
  const __half* const fine = p.fine[side] + static_cast<std::int64_t>(cell) * kNeuflowTokens;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int c = lane + i * kLanes;
    const __half value = __ldg(fine + c);
    p.out_context[to * 2 * kNeuflowContext + c] =
        __hgt(value, __float2half_rn(0.F)) ? value : __float2half_rn(0.F);
    p.out_context[to * 2 * kNeuflowContext + kNeuflowContext + c] =
        __ldg(p.context + coarse * kNeuflowContext + c);
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int c = lane + i * kLanes;
    p.out_features[to * 2 * kNeuflowFeatures + c] = __ldg(fine + kNeuflowContext + c);
    p.out_features[to * 2 * kNeuflowFeatures + kNeuflowFeatures + c] =
        __ldg(p.features + coarse * kNeuflowFeatures + c);
  }
  if (lane != 0) return;
  const float2 flow = corrected(p.flow[coarse], p.last[side] + static_cast<std::int64_t>(from) * p.stride);
  p.out_flow[to] = make_float2(2.F * flow.x, 2.F * flow.y);
}

// --- Upsampling ---

__global__ void mask_flow_kernel(Both last, int stride, int cells, float2* flow, uint4* out) {
  constexpr int kEights = kMaskFlow / 8;
  const int thread = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
  const int side = static_cast<int>(blockIdx.y), cell = thread / kEights, eight = thread % kEights;
  if (cell >= cells) return;
  const std::int64_t at = static_cast<std::int64_t>(side) * cells + cell;
  uint4 value = make_uint4(0U, 0U, 0U, 0U);
  if (eight == 0) {
    const float2 v = corrected(flow[at], last[side] + static_cast<std::int64_t>(cell) * stride);
    flow[at] = v;
    value.x = ptx::half2_bits(v.x, v.y);
  }
  out[at * kEights + eight] = value;
}

// A thread for each pixel, two warps for a cell; the first nine lanes read the flows around it for the
// others.
__global__ void expand_kernel(const __half* logits, const float2* flow, int height, int width, float* out) {
  constexpr int kPixels = kNeuflowFactor * kNeuflowFactor, kAround = 9;
  const int thread = static_cast<int>(blockIdx.x) * kThreads + static_cast<int>(threadIdx.x);
  const int side = static_cast<int>(blockIdx.y), cell = thread / kPixels, pixel = thread % kPixels;
  const int lane = thread % kLanes, cells = height * width;
  if (cell >= cells) return;
  const std::int64_t at = static_cast<std::int64_t>(side) * cells;
  const int row = cell / width, column = cell % width;
  float2 mine = make_float2(0.F, 0.F);
  if (lane < kAround) {
    const int y = row + lane / 3 - 1, x = column + lane % 3 - 1;
    if (y >= 0 && y < height && x >= 0 && x < width) mine = __ldg(flow + at + y * width + x);
  }
  const __half* const from = logits + (at + cell) * kAround * kPixels + pixel;
  float weights[kAround], peak = -CUDART_INF_F;
#pragma unroll
  for (int tap = 0; tap < kAround; ++tap) {
    weights[tap] = __half2float(__ldg(from + tap * kPixels));
    peak = fmaxf(peak, weights[tap]);
  }
  constexpr float kLog2e = 1.4426950408889634F;
  const float neg_peak = -peak * kLog2e;
  float total = 0.F, x = 0.F, y = 0.F;
#pragma unroll
  for (int tap = 0; tap < kAround; ++tap) {
    const float weight = ptx::exp2_fast(fmaf(weights[tap], kLog2e, neg_peak));
    total += weight;
    x = fmaf(weight, __shfl_sync(0xffffffffU, mine.x, tap), x);
    y = fmaf(weight, __shfl_sync(0xffffffffU, mine.y, tap), y);
  }
  const int across = width * kNeuflowFactor;
  const std::int64_t plane = static_cast<std::int64_t>(cells) * kPixels;
  float* const to = out + 2 * side * plane + (row * kNeuflowFactor + pixel / kNeuflowFactor) * across +
                    column * kNeuflowFactor + pixel % kNeuflowFactor;
  const float gain = static_cast<float>(kNeuflowFactor) * ptx::inverse_fast(total);
  to[0] = gain * x;
  to[plane] = gain * y;
}

}  // namespace

cudaError_t launch_cells(cudaStream_t stream, const void* image, Cells eighth, void* pooled, void* coarse,
                         void* pixels) {
  const auto* const from = static_cast<const __half*>(image);
  cells_kernel<<<blocks_for(std::int64_t{eighth.count()} * kLanes), kThreads, 0, stream>>>(
      from, eighth.height, eighth.width, static_cast<__half*>(pooled), static_cast<__half*>(pixels));
  coarse_cells_kernel<<<blocks_for(std::int64_t{eighth.count() / 4} * kLanes), kThreads, 0, stream>>>(
      from, eighth.height / 2, eighth.width / 2, static_cast<__half*>(coarse));
  return cudaGetLastError();
}

cudaError_t launch_fold(cudaStream_t stream, const void* fine, Cells eighth, void* folded) {
  static_assert(kNeuflowFold == 4 * kNeuflowTokens);
  fold_kernel<<<blocks_for(std::int64_t{eighth.count()} * (kNeuflowTokens / 8)), kThreads, 0, stream>>>(
      static_cast<const uint4*>(fine), eighth.height / 2, eighth.width / 2, static_cast<uint4*>(folded));
  return cudaGetLastError();
}

cudaError_t launch_tokens(cudaStream_t stream, const std::array<const void*, 2>& coarse, Cells cells,
                          void* tokens) {
  const dim3 grid(blocks_for(std::int64_t{cells.count()} * (kNeuflowTokens / 2)), 2);
  tokens_kernel<<<grid, kThreads, 0, stream>>>(both(coarse), cells.height, cells.width,
                                               static_cast<__half2*>(tokens));
  return cudaGetLastError();
}

cudaError_t launch_join(cudaStream_t stream, const void* tokens, const void* message, const float* gain,
                        const float* offset, Cells cells, void* joined) {
  join_kernel<<<blocks_for(std::int64_t{2} * cells.count() * kLanes), kThreads, 0, stream>>>(
      static_cast<const __half*>(tokens), static_cast<const __half*>(message), Norm{gain, offset},
      2 * cells.count(), static_cast<__half*>(joined));
  return cudaGetLastError();
}

cudaError_t launch_add(cudaStream_t stream, const void* update, const float* gain, const float* offset,
                       Cells cells, void* tokens) {
  add_kernel<<<blocks_for(std::int64_t{2} * cells.count() * kLanes), kThreads, 0, stream>>>(
      static_cast<const __half*>(update), Norm{gain, offset}, 2 * cells.count(),
      static_cast<__half*>(tokens));
  return cudaGetLastError();
}

cudaError_t launch_gelu(cudaStream_t stream, void* data, std::int64_t values) {
  gelu_kernel<<<blocks_for(values / 8), kThreads, 0, stream>>>(static_cast<uint4*>(data),
                                                               static_cast<int>(values / 8));
  return cudaGetLastError();
}

cudaError_t launch_leave(cudaStream_t stream, const void* tokens, const float* scale, const float* shift,
                         Cells cells, void* context, void* features) {
  leave_kernel<<<blocks_for(std::int64_t{2} * cells.count() * kLanes), kThreads, 0, stream>>>(
      static_cast<const __half*>(tokens), scale, shift, 2 * cells.count(), static_cast<__half*>(context),
      static_cast<__half*>(features));
  return cudaGetLastError();
}

cudaError_t launch_descend(cudaStream_t stream, const Descent& from, Cells eighth, void* features,
                           void* context, float* flow) {
  const DescentParams p{.fine = both(from.fine),
                        .last = both(from.last),
                        .features = static_cast<const __half*>(from.features),
                        .context = static_cast<const __half*>(from.context),
                        .flow = reinterpret_cast<const float2*>(from.flow),
                        .out_features = static_cast<__half*>(features),
                        .out_context = static_cast<__half*>(context),
                        .out_flow = reinterpret_cast<float2*>(flow),
                        .stride = from.stride,
                        .height = eighth.height,
                        .width = eighth.width};
  const dim3 grid(blocks_for(std::int64_t{eighth.count()} * kLanes), 2);
  descend_kernel<<<grid, kThreads, 0, stream>>>(p);
  return cudaGetLastError();
}

cudaError_t launch_mask_flow(cudaStream_t stream, const std::array<const void*, 2>& last, int stride,
                             Cells cells, float* flow, void* out) {
  const dim3 grid(blocks_for(std::int64_t{cells.count()} * (kMaskFlow / 8)), 2);
  mask_flow_kernel<<<grid, kThreads, 0, stream>>>(both(last), stride, cells.count(),
                                                  reinterpret_cast<float2*>(flow), static_cast<uint4*>(out));
  return cudaGetLastError();
}

cudaError_t launch_expand(cudaStream_t stream, const void* logits, const float* flow, Cells cells,
                          float* out) {
  const dim3 grid(blocks_for(std::int64_t{cells.count()} * kNeuflowFactor * kNeuflowFactor), 2);
  expand_kernel<<<grid, kThreads, 0, stream>>>(static_cast<const __half*>(logits),
                                               reinterpret_cast<const float2*>(flow), cells.height,
                                               cells.width, out);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda::neuflow
