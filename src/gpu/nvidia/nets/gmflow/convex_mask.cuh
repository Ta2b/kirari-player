// The end of GMFlow's convex upsampling, from the RTX 30 on (docs/cuda-kernels.md): what the flow adds to the
// hidden layer of the mask, its ReLU, the 1 × 1 that makes nine logits for each pixel of a cell, their
// softmax, and the enlarged flow. What the features give to the hidden layer comes from the resident Winograd
// (nets/gmflow/resident_convex.cu). Reference: GMFlow (arXiv 2111.13680), the convex upsampler of RAFT
// (arXiv 2003.12039).
//
// One block per SM, with the weights in its shared memory. Each warp takes sixteen cells after sixteen others
// and does them from end to end in its registers: while it reads or takes the softmax, the other warp of its
// scheduler multiplies.
#pragma once

#include <cstdint>
#include <cuda_fp16.h>

#include "gpu/nvidia/kernels/conv/resident.cuh"
#include "gpu/nvidia/kernels/ptx.cuh"
#include "gpu/nvidia/nets/gmflow/block.cuh"
#include "gpu/nvidia/nets/gmflow/convex_math.h"

namespace kirari::gpu::cuda::gmflow_convex {

using resident::as_half2, resident::as_word;

inline constexpr int kHidden = 256;
inline constexpr int kHiddenTiles = kHidden / 8, kLogitTiles = kChannels / 8;  // of the products
inline constexpr float kLog2e = 1.4426950408889634F;

// Shared memory, as the host lays it out: the weights of the mask, [16 k16 tiles][9 times 2 n8 tiles][32
// lanes]; those of the flow, of its first eight taps then of the last one, [16 times 2 n8 tiles][32 lanes]
// and [8 times 4 n8 tiles][32 lanes]; the offsets of the logits, [9 times 2 n8 tiles][4 lanes], in f32.
inline constexpr std::uint32_t kMaskBytes = kHidden / 16 * kNeighbors * 512, kFlowAt = kMaskBytes,
                               kLastTapAt = kFlowAt + kHiddenTiles / 2 * 512,
                               kOffsetsAt = kLastTapAt + kHiddenTiles / 4 * 512,
                               kConvexBytes = kOffsetsAt + kNeighbors * 4 * 16;

struct ConvexParams {
  const uint4* hidden;   // [cell][256] FP16
  const float2* flow;    // [cell]
  const uint4* weights;  // kConvexBytes
  uint4* out;            // [x, y][4 · height][4 · width] FP32
  Grid grid;
};

// --- A warp ---

class ConvexWarp {
 public:
  __device__ __forceinline__ ConvexWarp(const ConvexParams& p, std::uint32_t shared)
      : p_(p), shared_(shared), lane_(threadIdx.x & 31), quarter_(threadIdx.x & 3) {}

  // The cells [first, first + 16); those past the end of the grid are left out.
  __device__ __forceinline__ void run(int first) {
    find(first);
    load();
    add_flow();
    logits();
#pragma unroll
    for (int r = 0; r < 2; ++r) expand(r);
  }

 private:
  // --- Cells ---

  // The two of the lane, and the flows around them: zero outside the grid.
  __device__ __forceinline__ void find(int first) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int asked = first + static_cast<int>(lane_ / 4) + 8 * r;
      there_[r] = asked < p_.grid.pixels();
      const int cell = there_[r] ? asked : 0;
      cell_[r] = cell;
#pragma unroll
      for (int tap = 0; tap < kNeighbors; ++tap) {
        const int neighbor = p_.grid.neighbor(cell, tap);
        const float2 v = __ldg(p_.flow + (neighbor < 0 ? cell : neighbor));
        flow_[r][tap] = neighbor < 0 ? make_float2(0.F, 0.F) : v;
      }
    }
  }

  // --- Hidden layer ---

  __device__ __forceinline__ void load() {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint4* const from = p_.hidden + static_cast<std::int64_t>(cell_[r]) * (kHidden / 8) + quarter_;
#pragma unroll
      for (int c = 0; c < kHiddenTiles / 4; ++c) {
        const uint4 v = __ldg(from + 4 * c);
        hidden_[4 * c][r] = v.x;
        hidden_[4 * c + 1][r] = v.y;
        hidden_[4 * c + 2][r] = v.z;
        hidden_[4 * c + 3][r] = v.w;
      }
    }
  }
  // The products of the eighteen inputs that the flows are, then the ReLU.
  __device__ __forceinline__ void add_flow() {
    const auto halves = [&](int r, int tap) {
      return as_word(__floats2half2_rn(flow_[r][tap].x, flow_[r][tap].y));
    };
    std::uint32_t taps[2][8];
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int tap = 0; tap < 8; ++tap) taps[r][tap] = halves(r, tap);
    const auto of_lane = [&](int r, int from) {
      const std::uint32_t low = quarter_ & 1 ? taps[r][from + 1] : taps[r][from];
      const std::uint32_t high = quarter_ & 1 ? taps[r][from + 3] : taps[r][from + 2];
      return quarter_ & 2 ? high : low;
    };
    const std::uint32_t a[4] = {of_lane(0, 0), of_lane(1, 0), of_lane(0, 4), of_lane(1, 4)};
#pragma unroll
    for (int n = 0; n < kHiddenTiles; n += 2) {
      const uint4 w = weights(kFlowAt, n / 2);
      ptx::mma_f16(hidden_[n], a, w.x, w.y);
      ptx::mma_f16(hidden_[n + 1], a, w.z, w.w);
    }
    const std::uint32_t last[2] = {quarter_ == 0 ? halves(0, 8) : 0U, quarter_ == 0 ? halves(1, 8) : 0U};
#pragma unroll
    for (int n = 0; n < kHiddenTiles; n += 4) {
      const uint4 w = weights(kLastTapAt, n / 4);
      ptx::mma_f16(hidden_[n], last, w.x);
      ptx::mma_f16(hidden_[n + 1], last, w.y);
      ptx::mma_f16(hidden_[n + 2], last, w.z);
      ptx::mma_f16(hidden_[n + 3], last, w.w);
    }
#pragma unroll
    for (auto& tile : hidden_)
#pragma unroll
      for (std::uint32_t& v : tile) v = as_word(__hmax2(as_half2(v), __float2half2_rn(0.F)));
  }

  // --- Mask ---

  __device__ __forceinline__ void logits() {
#pragma unroll
    for (int n = 0; n < kLogitTiles; n += 2) {
      const uint4 v = ptx::lds128(shared_ + kOffsetsAt + (static_cast<std::uint32_t>(2 * n) + quarter_) * 16);
      const std::uint32_t lo = ptx::half2_bits(__uint_as_float(v.x), __uint_as_float(v.y));
      const std::uint32_t hi = ptx::half2_bits(__uint_as_float(v.z), __uint_as_float(v.w));
      logits_[n][0] = logits_[n][1] = lo;
      logits_[n + 1][0] = logits_[n + 1][1] = hi;
    }
#pragma unroll
    for (int k = 0; k < kHiddenTiles / 2; ++k) {
      const std::uint32_t a[4] = {hidden_[2 * k][0], hidden_[2 * k][1], hidden_[2 * k + 1][0],
                                  hidden_[2 * k + 1][1]};
#pragma unroll
      for (int n = 0; n < kLogitTiles; n += 2) {
        const uint4 w = weights(0U, k * kNeighbors + n / 2);
        ptx::mma_f16(logits_[n], a, w.x, w.y);
        ptx::mma_f16(logits_[n + 1], a, w.z, w.w);
      }
    }
  }
  // The four pixels of the lane in a cell, a row of it: for each of them, the mean of the flows around the
  // cell by the softmax of its nine logits.
  __device__ __forceinline__ void expand(int r) const {
    float x[kFactor], y[kFactor];
#pragma unroll
    for (int i = 0; i < kFactor; ++i) {
      const auto logit = [&](int tap) {
        const float2 p = ptx::unpack_half2(logits_[2 * tap + i / 2][r]);
        return (i & 1) == 0 ? p.x : p.y;
      };
      float peak = logit(0);
#pragma unroll
      for (int tap = 1; tap < kNeighbors; ++tap) peak = fmaxf(peak, logit(tap));
      const float reference = -kLog2e * peak;
      float total = 0.F;
      x[i] = y[i] = 0.F;
#pragma unroll
      for (int tap = 0; tap < kNeighbors; ++tap) {
        const float weight = ptx::exp2_fast(fmaf(logit(tap), kLog2e, reference));
        total += weight;
        x[i] = fmaf(weight, flow_[r][tap].x, x[i]);
        y[i] = fmaf(weight, flow_[r][tap].y, y[i]);
      }
      const float scale = static_cast<float>(kFactor) * ptx::inverse_fast(total);
      x[i] *= scale;
      y[i] *= scale;
    }
    if (!there_[r]) return;
    const Grid g = p_.grid;
    const int row = cell_[r] / g.width, column = cell_[r] - row * g.width;
    uint4* const to =
        p_.out + static_cast<std::int64_t>(kFactor * row + static_cast<int>(quarter_)) * g.width + column;
    const auto four = [](const float (&v)[kFactor]) {
      return make_uint4(__float_as_uint(v[0]), __float_as_uint(v[1]), __float_as_uint(v[2]),
                        __float_as_uint(v[3]));
    };
    to[0] = four(x);
    to[std::int64_t{kFactor} * g.pixels()] = four(y);
  }

  __device__ __forceinline__ uint4 weights(std::uint32_t table, int i) const {
    return ptx::lds128(shared_ + table + static_cast<std::uint32_t>(i) * 512 + lane_ * 16);
  }

  const ConvexParams& p_;
  std::uint32_t shared_;
  unsigned lane_, quarter_;  // the latter: which four pixels of a cell, or which channels
  int cell_[2];              // of the rows lane / 4 and lane / 4 + 8 of the products
  bool there_[2];
  float2 flow_[2][kNeighbors];
  std::uint32_t hidden_[kHiddenTiles][2];
  std::uint32_t logits_[kLogitTiles][2];
};

// --- The block ---

static __global__ void __launch_bounds__(gmflow::kThreads, 1) expand_masked(ConvexParams p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800  // sm_75 has neither cp.async nor the shared memory
  extern __shared__ unsigned char memory[];
  const std::uint32_t shared = ptx::smem_u32(memory);
  for (std::uint32_t i = threadIdx.x; i < kConvexBytes / 16; i += gmflow::kThreads)
    ptx::cp_async16(shared + i * 16, p.weights + i, true);
  ptx::cp_async_wait_all();
  gmflow::barrier();
  ConvexWarp warp(p, shared);
  const resident::Share mine = resident::share((p.grid.pixels() + 15) / 16);
  for (unsigned i = threadIdx.x / 32; i < mine.count; i += gmflow::kWarps)
    warp.run(static_cast<int>(mine.first + i) * 16);
#endif
}

}  // namespace kirari::gpu::cuda::gmflow_convex
