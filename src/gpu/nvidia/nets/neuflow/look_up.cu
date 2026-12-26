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

constexpr int kWarps = 4, kThreads = 32 * kWarps, kLanes = 32;
constexpr int kAcross = kNeuflowSide + 1, kAround = kAcross * kAcross;
constexpr int kHeld = 128;  // kAround, up to a multiple of the lanes
constexpr int kMine = kHeld / kLanes, kFour = kNeuflowFeatures / kLanes;
constexpr float kScale = 0.08838834764831845F;  // 1/√128
static_assert(kMine == 4 && kFour == 4 && kAround <= kHeld);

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

// The part of a lane in the products by the cells around (y0, x0), from: its channels in the first cell of
// the other image. Whole: they are all in the image, and their places are known from one of each row.
template <bool Whole>
__device__ __forceinline__ void multiply(float (&part)[kHeld], const Four& q, const __half* from, int y0,
                                         int x0, int height, int width) {
#pragma unroll
  for (int r = 0; r < kAcross; ++r) {
    const int y = y0 - kNeuflowRadius + r, x = x0 - kNeuflowRadius;
    const int row = Whole ? y : min(max(y, 0), height - 1);
    const auto* const cells = reinterpret_cast<const uint2*>(
        from + static_cast<std::int64_t>(row * width + (Whole ? x : 0)) * kNeuflowFeatures);
#pragma unroll
    for (int c = 0; c < kAcross; ++c) {
      constexpr int kNext = kNeuflowFeatures / 4;
      if constexpr (Whole) {
        part[r * kAcross + c] = product(q, four_of(__ldg(cells + c * kNext)));
      } else {
        const bool in = y == row && x + c >= 0 && x + c < width;
        const uint2 bits = __ldg(cells + min(max(x + c, 0), width - 1) * kNext);
        part[r * kAcross + c] = in ? product(q, four_of(bits)) : 0.F;
      }
    }
  }
}

// The sums over the warp of part[0..128), of which lane l keeps those of l · 4 and after.
__device__ __forceinline__ void gather(float (&part)[kHeld], unsigned lane) {
  // At each step a lane gives the half that its partner keeps: the low one to a lane whose bit is zero.
  const auto step = [&]<int Half>() {
    constexpr unsigned kBit = Half / kMine;
    const bool high = (lane & kBit) != 0;
#pragma unroll
    for (int i = 0; i < Half; ++i) {
      const float given = high ? part[i] : part[Half + i], kept = high ? part[Half + i] : part[i];
      part[i] = kept + __shfl_xor_sync(0xffffffffU, given, kBit);
    }
  };
  step.template operator()<64>();
  step.template operator()<32>();
  step.template operator()<16>();
  step.template operator()<8>();
  step.template operator()<4>();
}

__global__ void __launch_bounds__(kThreads) look_up_kernel(Params p) {
  __shared__ float shared[kWarps][kHeld];
  const int warp = static_cast<int>(threadIdx.x) / kLanes, lane = static_cast<int>(threadIdx.x) % kLanes;
  const int side = static_cast<int>(blockIdx.y), cells = p.height * p.width;
  const int cell = static_cast<int>(blockIdx.x) * kWarps + warp;
  if (cell >= cells) return;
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
  const float u = within(static_cast<float>(cell % p.width) + flow.x, p.width);
  const float v = within(static_cast<float>(cell / p.width) + flow.y, p.height);
  const int x0 = __float2int_rd(u), y0 = __float2int_rd(v);
  const float wx = u - static_cast<float>(x0), wy = v - static_cast<float>(y0);

  const __half *const first = side == 0 ? p.features[0] : p.features[1], *const other = side == 0
                                                                                            ? p.features[1]
                                                                                            : p.features[0];
  const Four q = four_of(*reinterpret_cast<const uint2*>(
      first + static_cast<std::int64_t>(cell) * kNeuflowFeatures + lane * kFour));
  const __half* const others = other + lane * kFour;
  float part[kHeld];
#pragma unroll
  for (int i = kAround; i < kHeld; ++i) part[i] = 0.F;
  const bool whole = y0 >= kNeuflowRadius && y0 + kNeuflowRadius + 1 < p.height && x0 >= kNeuflowRadius &&
                     x0 + kNeuflowRadius + 1 < p.width;
  if (whole)
    multiply<true>(part, q, others, y0, x0, p.height, p.width);
  else
    multiply<false>(part, q, others, y0, x0, p.height, p.width);
  gather(part, static_cast<unsigned>(lane));
#pragma unroll
  for (int i = 0; i < kMine; ++i) shared[warp][lane * kMine + i] = part[i] * kScale;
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
  look_up_kernel<<<dim3(static_cast<unsigned>((cells.count() + kWarps - 1) / kWarps), 2), kThreads, 0,
                   stream>>>(p);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda::neuflow
