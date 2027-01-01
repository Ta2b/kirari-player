// GMFlow's local matching at a quarter of the image (kernels.h): the correlation of each token with its
// neighbours, the softmax and the flow correction. Reference: GMFlow (arXiv 2111.13680).
//
// The softmax weighs displacements, in FP32. The ONNX graph weighs the positions themselves and subtracts the
// token's afterwards: in FP16, the rounding of the weights then grows with the position, and most of the
// error of the flow came from there.
//
// A warp keeps sixteen tokens of a row in its registers, the A fragments of its products; the block has four
// rows. The neighbours of all four, 24 tokens wide, go by through shared memory two rows at a time, in three
// buffers: one is multiplied while the two after it arrive.
#include <cstdint>
#include <cuda_fp16.h>
#include <limits>

#include "gpu/nvidia/nets/gmflow/kernels.h"
#include "gpu/nvidia/nets/gmflow/propagation.cuh"

namespace kirari::gpu::cuda {
namespace {

namespace gp = gmflow_propagation;
namespace cn = conv_native;

constexpr int kThreads = 128, kWarps = kThreads / 32;
constexpr int kSide = 16;    // tokens of a warp
constexpr int kAcross = 24;  // neighbours of a row that a warp needs, three n8 tiles
constexpr int kStageRows = 2;
constexpr int kStageBytes = kStageRows * kAcross * gp::kLds * 2;
constexpr int kBuffers = 3;  // the last one first holds the tokens of the block
constexpr int kSharedBytes = (kBuffers - 1) * kStageBytes + kWarps * kSide * gp::kLds * 2;
constexpr float kScale = gp::kLog2e / 11.313708498984761F;  // 1/√128, in base 2.
static_assert(kWarps * kSide >= kStageRows * kAcross);

struct Params {
  const __half* query;
  const __half* keys;
  const float2* flow;
  float2* out;
  int height, width;

  __device__ __forceinline__ bool has(int x, int y) const {
    return static_cast<unsigned>(x) < static_cast<unsigned>(width) &&
           static_cast<unsigned>(y) < static_cast<unsigned>(height);
  }
};

// The softmax of a token over its window, as the four threads that hold its row of the products share it.
struct Share {
  float top = -INFINITY, denominator = 0.F, x = 0.F, y = 0.F;
};

// Rows of tokens of a direction in shared memory, zeros outside the image.
template <int Columns, int Rows>
__device__ __forceinline__ void call(std::uint32_t to, const __half* tokens, const Params& p, int x0,
                                     int y0) {
  const int chunk = static_cast<int>(threadIdx.x) & 15;
#pragma unroll
  for (int i = static_cast<int>(threadIdx.x) >> 4; i < Rows * Columns; i += kThreads / 16) {
    const int x = x0 + i % Columns, y = y0 + i / Columns;
    const bool ok = p.has(x, y);
    const auto at = ok ? static_cast<std::int64_t>(y) * p.width + x : 0;
    cn::cp_async16(to + static_cast<std::uint32_t>((i * gp::kLds + chunk * 8) * 2),
                   tokens + at * gp::kD + chunk * 8, ok);
  }
}

// Adds to the token of half h of the products the neighbours of a row, `down` rows below it.
template <bool kPropagation>
__device__ __forceinline__ void add(Share& share, const cn::Frag<cn::Acc::kF16> (&scores)[kAcross / 8], int h,
                                    const Params& p, const float2* flow, int x0, int y, int down) {
  constexpr int kRadius = kPropagation ? 1 : 4;
  const int lane = static_cast<int>(threadIdx.x) & 31, t = lane & 3;
  const int own_column = (lane >> 2) + 8 * h;
  float score[kAcross / 4], across[kAcross / 4];
  float top = -INFINITY;
#pragma unroll
  for (int i = 0; i < kAcross / 4; ++i) {
    const int column = i / 2 * 8 + 2 * t + i % 2, right = column - kRadius - own_column;
    const float2 v = scores[i / 2].pair(h);
    const bool taken =
        right >= -kRadius && right <= kRadius && (kPropagation || p.has(x0 - kRadius + column, y));
    score[i] = taken ? (i % 2 == 0 ? v.x : v.y) * kScale : -INFINITY;
    across[i] = static_cast<float>(right);
    top = fmaxf(top, score[i]);
  }
  const float next = fmaxf(share.top, ptx::quad_max(top));
  const float before = share.top == -INFINITY ? 0.F : ptx::exp2_fast(share.top - next);
  share.top = next;
  float total = 0.F, x = 0.F, y_sum = 0.F;
#pragma unroll
  for (int i = 0; i < kAcross / 4; ++i) {
    const float weight = score[i] == -INFINITY ? 0.F : ptx::exp2_fast(score[i] - next);
    total += weight;
    if constexpr (kPropagation) {
      const int nx = x0 - kRadius + i / 2 * 8 + 2 * t + i % 2;
      const float2 v = weight > 0.F && p.has(nx, y)
                           ? __ldg(flow + static_cast<std::int64_t>(y) * p.width + nx)
                           : make_float2(0.F, 0.F);
      x = fmaf(weight, v.x, x);
      y_sum = fmaf(weight, v.y, y_sum);
    } else {
      x = fmaf(weight, across[i], x);
    }
  }
  if constexpr (!kPropagation) y_sum = total * static_cast<float>(down);
  share.denominator = fmaf(share.denominator, before, total);
  share.x = fmaf(share.x, before, x);
  share.y = fmaf(share.y, before, y_sum);
}

template <bool kPropagation>
__global__ void __launch_bounds__(kThreads) local_kernel(Params p) {
  constexpr int kRadius = kPropagation ? 1 : 4;
  constexpr int kStages = (2 * kRadius + kWarps) / kStageRows;
  static_assert(kStages * kStageRows == 2 * kRadius + kWarps && kSide + 2 * kRadius <= kAcross);
  __shared__ __align__(16) unsigned char raw[kSharedBytes];
  const std::uint32_t shared = cn::smem_u32(raw);
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const int x0 = static_cast<int>(blockIdx.x) * kSide, y0 = static_cast<int>(blockIdx.y) * kWarps;
  const auto base = static_cast<std::int64_t>(blockIdx.z) * p.width * p.height;
  const __half* const keys = p.keys + base * gp::kD;
  const float2* const flow = p.flow + base;
  const auto stage = [&](int s) {
    if (s < kStages)
      call<kAcross, kStageRows>(shared + static_cast<std::uint32_t>(s % kBuffers * kStageBytes), keys, p,
                                x0 - kRadius, y0 - kRadius + s * kStageRows);
    gp::cp_async_commit();
  };

  const std::uint32_t own = shared + static_cast<std::uint32_t>((kBuffers - 1) * kStageBytes);
  call<kSide, kWarps>(own, p.query + base * gp::kD, p, x0, y0);
  stage(0);
  stage(1);
  gp::cp_async_wait<1>();
  __syncthreads();
  std::uint32_t query[gp::kSteps][4];
#pragma unroll
  for (int k = 0; k < gp::kSteps; ++k)
    cn::ldmatrix4(query[k],
                  own + static_cast<std::uint32_t>(
                            ((warp * kSide + (lane & 15)) * gp::kLds + (lane >> 4) * 8 + k * 16) * 2));
  __syncthreads();
  stage(2);

  Share share[2];
#pragma unroll 1
  for (int s = 0; s < kStages; ++s) {
#pragma unroll
    for (int r = 0; r < kStageRows; ++r) {
      const int down = s * kStageRows + r - kRadius - warp, y = y0 + warp + down;
      const bool inside = static_cast<unsigned>(y) < static_cast<unsigned>(p.height);
      if (down < -kRadius || down > kRadius || !(kPropagation || inside)) continue;
      // ldmatrix.x4: the eight keys of an n8 tile, by the channels of two k steps.
      const std::uint32_t tile =
          shared + static_cast<std::uint32_t>(s % kBuffers * kStageBytes +
                                              ((r * kAcross + (lane & 7)) * gp::kLds + (lane >> 3) * 8) * 2);
      cn::Frag<cn::Acc::kF16> scores[kAcross / 8];
#pragma unroll
      for (auto& one : scores) one.clear();
#pragma unroll
      for (int k = 0; k < gp::kSteps; k += 2)
#pragma unroll
        for (int nt = 0; nt < kAcross / 8; ++nt) {
          std::uint32_t b[4];
          cn::ldmatrix4(b, tile + static_cast<std::uint32_t>((nt * 8 * gp::kLds + k * 16) * 2));
          scores[nt].mma(query[k], b[0], b[1]);
          scores[nt].mma(query[k + 1], b[2], b[3]);
        }
#pragma unroll
      for (int h = 0; h < 2; ++h) add<kPropagation>(share[h], scores, h, p, flow, x0, y, down);
    }
    if (s + 1 == kStages) break;
    gp::cp_async_wait<1>();
    __syncthreads();
    stage(s + kBuffers);
  }
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const float inv_total = ptx::inverse_fast(ptx::quad_sum(share[h].denominator));
    float2 result = make_float2(ptx::quad_sum(share[h].x) * inv_total, ptx::quad_sum(share[h].y) * inv_total);
    const int x = x0 + (lane >> 2) + 8 * h, y = y0 + warp;
    if ((lane & 3) != 0 || !p.has(x, y)) continue;
    const auto at = static_cast<std::int64_t>(y) * p.width + x;
    if constexpr (!kPropagation) {
      const float2 initial = __ldg(flow + at);
      result.x += initial.x;
      result.y += initial.y;
    }
    p.out[base + at] = result;
  }
}

bool aligned(const void* p, std::size_t bytes) {
  return p != nullptr && reinterpret_cast<std::uintptr_t>(p) % bytes == 0;
}

template <bool kPropagation>
cudaError_t launch(cudaStream_t stream, const void* query, const void* keys, const void* flow, int height,
                   int width, void* out) {
  const auto area = static_cast<std::int64_t>(height) * width;
  if (height < 1 || width < 1 || area > std::numeric_limits<int>::max() || !aligned(query, 16) ||
      !aligned(keys, 16) || !aligned(flow, alignof(float2)) || !aligned(out, alignof(float2)) ||
      query == out || keys == out || (kPropagation && flow == out))
    return cudaErrorInvalidValue;
  const auto* q = static_cast<const __half*>(query);
  const auto* k = kPropagation ? static_cast<const __half*>(keys) : q + 2 * area * gp::kD;
  const Params p{q, k, static_cast<const float2*>(flow), static_cast<float2*>(out), height, width};
  const dim3 grid(static_cast<unsigned>((width + kSide - 1) / kSide),
                  static_cast<unsigned>((height + kWarps - 1) / kWarps), 2);
  local_kernel<kPropagation><<<grid, kThreads, 0, stream>>>(p);
  return cudaGetLastError();
}

}  // namespace

cudaError_t launch_gmflow_local_match(cudaStream_t stream, const void* tokens, const void* initial,
                                      int height, int width, void* out) {
  return launch<false>(stream, tokens, tokens, initial, height, width, out);
}

cudaError_t launch_gmflow_local_propagate(cudaStream_t stream, const void* query, const void* keys,
                                          const void* flow, int height, int width, void* out) {
  return launch<true>(stream, query, keys, flow, height, width, out);
}

}  // namespace kirari::gpu::cuda
