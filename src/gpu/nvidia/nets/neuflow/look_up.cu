// What an iteration of the native NeuFlow reads (nets/neuflow/kernels.h): the correlations of a cell with
// those around where its flow leads in the other image, computed at the moment they are read. The volume of
// all the pairs of cells, which the network is written with, would hold 2 · 8160² values at 1080p for the 10²
// that a cell reads.
//
// A warp for each cell. A lane has four of the 128 channels: its part of the products by the 10 × 10 cells
// around, then the lanes exchange halves, so that each ends with the whole sums of a few of them (a reduction
// and a scatter at once, 96 exchanges where a sum of each would take 500).
#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/nets/neuflow/kernels.h"
#include "onnx/neuflow.h"

namespace kirari::gpu::cuda::neuflow {
namespace {

using onnx::kNeuflowContext, onnx::kNeuflowCorrelations, onnx::kNeuflowFeatures, onnx::kNeuflowRadius,
    onnx::kNeuflowSide, onnx::kNeuflowStateLimit;

constexpr int kWarps = 8, kThreads = 32 * kWarps, kLanes = 32;
constexpr int kTileW = 4, kTileH = 2;  // 2D spatial tile of cells per block for L1 neighbor reuse
static_assert(kTileW * kTileH == kWarps);
constexpr int kAcross = kNeuflowSide + 1, kAround = kAcross * kAcross;
constexpr int kHeld = 128;  // kAround, up to a multiple of the lanes
constexpr int kChunk = 32;
constexpr int kFour = kNeuflowFeatures / kLanes;
constexpr float kScale = 0.08838834764831845F;  // 1/√128
static_assert(kFour == 4 && kAround == 100 && kAround <= kHeld);

struct Params {
  const __half* features[2];
  const __half* last[2];
  float2* flow;     // [2][cell]
  __half2* moving;  // [2][cell][192]
  int stride, height, width;
};

// Four channels, by two.
struct Four {
  __half2 a, b;
};
__device__ __forceinline__ Four four_of(uint2 bits) {
  return {*reinterpret_cast<const __half2*>(&bits.x), *reinterpret_cast<const __half2*>(&bits.y)};
}
__device__ __forceinline__ float product(const Four& q, const Four& k) {
  const float2 sums = __half22float2(__hfma2(q.b, k.b, __hmul2(q.a, k.a)));
  return sums.x + sums.y;
}

template <bool Whole>
__device__ __forceinline__ float dot_at(const Four& q, const __half* from, int y0, int x0, int r, int c,
                                        int height, int width) {
  constexpr int kNext = kNeuflowFeatures / 4;
  const int y = y0 - kNeuflowRadius + r;
  const int x = x0 - kNeuflowRadius + c;
  const int row = Whole ? y : min(max(y, 0), height - 1);
  const auto* const cells = reinterpret_cast<const uint2*>(
      from + static_cast<std::int64_t>(row * width) * kNeuflowFeatures);
  if constexpr (Whole) {
    return product(q, four_of(__ldg(cells + x * kNext)));
  } else {
    const bool in = y == row && x >= 0 && x < width;
    const uint2 bits = __ldg(cells + min(max(x, 0), width - 1) * kNext);
    return in ? product(q, four_of(bits)) : 0.F;
  }
}

// The sums over the warp of 32 neighbors: lane l comes out with the full sum of neighbor l.
__device__ __forceinline__ float gather32(float (&part)[kChunk], unsigned lane) {
  const auto step = [&]<int Half>() {
    const bool high = (lane & static_cast<unsigned>(Half)) != 0U;
#pragma unroll
    for (int i = 0; i < Half; ++i) {
      const float given = high ? part[i] : part[Half + i];
      const float kept = high ? part[Half + i] : part[i];
      part[i] = kept + __shfl_xor_sync(0xffffffffU, given, Half);
    }
  };
  step.template operator()<16>();
  step.template operator()<8>();
  step.template operator()<4>();
  step.template operator()<2>();
  step.template operator()<1>();
  return part[0];
}

// Computes the 10 × 10 correlations in chunks of 32 to cut register pressure from 128 floats to 32 floats.
template <bool Whole>
__device__ __forceinline__ void compute_window(float* dst, const Four& q, const __half* from, int y0, int x0,
                                               int height, int width, unsigned lane) {
#pragma unroll
  for (int ch = 0; ch < 3; ++ch) {
    float part[kChunk];
#pragma unroll
    for (int i = 0; i < kChunk; ++i) {
      const int idx = ch * kChunk + i;
      part[i] = dot_at<Whole>(q, from, y0, x0, idx / kAcross, idx % kAcross, height, width);
    }
    dst[ch * kChunk + static_cast<int>(lane)] = gather32(part, lane) * kScale;
  }
  constexpr int kTail = kAround - 3 * kChunk;
  float tail[kTail];
#pragma unroll
  for (int i = 0; i < kTail; ++i) {
    const int idx = 3 * kChunk + i;
    tail[i] = dot_at<Whole>(q, from, y0, x0, idx / kAcross, idx % kAcross, height, width);
  }
#pragma unroll
  for (int i = 0; i < kTail; ++i) {
    const float sum = ptx::warp_sum_down(tail[i]);
    if (lane == 0U) dst[3 * kChunk + i] = sum * kScale;
  }
}

__global__ void __launch_bounds__(kThreads) look_up_kernel(Params p) {
  __shared__ float shared[kWarps][kHeld];
  const int warp = static_cast<int>(threadIdx.x) / kLanes, lane = static_cast<int>(threadIdx.x) % kLanes;
  const int side = static_cast<int>(blockIdx.z), cells = p.height * p.width;
  const int cx = static_cast<int>(blockIdx.x) * kTileW + (warp & (kTileW - 1));
  const int cy = static_cast<int>(blockIdx.y) * kTileH + (warp / kTileW);
  if (cx >= p.width || cy >= p.height) return;
  const int cell = cy * p.width + cx;
  const std::int64_t at = static_cast<std::int64_t>(side) * cells + cell;
  const __half* const left = side == 0 ? p.last[0] : p.last[1];
  const __half* const last = left != nullptr ? left + static_cast<std::int64_t>(cell) * p.stride : nullptr;
  float2 flow = p.flow[at];
  if (last != nullptr) {
    flow.x += __half2float(last[kNeuflowContext]);
    flow.y += __half2float(last[kNeuflowContext + 1]);
    if (lane == 0) p.flow[at] = flow;
  }
  // Beyond the image nothing is read, however far the flow leads.
  const auto within = [](float place, int size) {
    return fminf(fmaxf(place, -2.F * kAcross), static_cast<float>(size + 2 * kAcross));
  };
  const float u = within(static_cast<float>(cx) + flow.x, p.width);
  const float v = within(static_cast<float>(cy) + flow.y, p.height);
  const int x0 = __float2int_rd(u), y0 = __float2int_rd(v);
  const float wx = u - static_cast<float>(x0), wy = v - static_cast<float>(y0);

  const __half *const first = side == 0 ? p.features[0] : p.features[1], *const other = side == 0
                                                                                            ? p.features[1]
                                                                                            : p.features[0];
  const Four q = four_of(*reinterpret_cast<const uint2*>(
      first + static_cast<std::int64_t>(cell) * kNeuflowFeatures + lane * kFour));
  const __half* const others = other + lane * kFour;
  const bool whole = y0 >= kNeuflowRadius && y0 + kNeuflowRadius + 1 < p.height && x0 >= kNeuflowRadius &&
                     x0 + kNeuflowRadius + 1 < p.width;
  if (whole)
    compute_window<true>(shared[warp], q, others, y0, x0, p.height, p.width, static_cast<unsigned>(lane));
  else
    compute_window<false>(shared[warp], q, others, y0, x0, p.height, p.width, static_cast<unsigned>(lane));
  __syncwarp();

  const auto correlation = [&](int i) {
    const float* const c = shared[warp] + i % kNeuflowSide * kAcross + i / kNeuflowSide;
    const float above = fmaf(wx, c[1] - c[0], c[0]);
    const float below = fmaf(wx, c[kAcross + 1] - c[kAcross], c[kAcross]);
    return fmaf(wy, below - above, above);
  };
  const auto value = [&](int c) {
    if (c < kNeuflowContext)
      return last == nullptr ? 0.F
                             : fminf(fmaxf(__half2float(last[c]), -kNeuflowStateLimit), kNeuflowStateLimit);
    c -= kNeuflowContext;
    if (c < kNeuflowCorrelations) return correlation(c);
    c -= kNeuflowCorrelations;
    return c == 0 ? flow.x : c == 1 ? flow.y : 0.F;
  };
#pragma unroll
  for (int i = 0; i < kMoving / 2 / kLanes; ++i) {
    const int pair = i * kLanes + lane;
    p.moving[at * (kMoving / 2) + pair] = ptx::to_half2(value(2 * pair), value(2 * pair + 1));
  }
}

}  // namespace

cudaError_t launch_look_up(cudaStream_t stream, const LookUp& from, Cells cells, float* flow, void* moving) {
  const auto of = [](const void* data) { return static_cast<const __half*>(data); };
  const Params p{.features = {of(from.features[0]), of(from.features[1])},
                 .last = {of(from.last[0]), of(from.last[1])},
                 .flow = reinterpret_cast<float2*>(flow),
                 .moving = static_cast<__half2*>(moving),
                 .stride = from.stride,
                 .height = cells.height,
                 .width = cells.width};
  const dim3 grid(static_cast<unsigned>((cells.width + kTileW - 1) / kTileW),
                  static_cast<unsigned>((cells.height + kTileH - 1) / kTileH), 2);
  look_up_kernel<<<grid, kThreads, 0, stream>>>(p);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda::neuflow
