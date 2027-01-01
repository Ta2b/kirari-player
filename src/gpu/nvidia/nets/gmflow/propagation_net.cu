// The projections of GMFlow's flow propagation (net.h), one launch each.
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/nets/gmflow/net.h"
#include "gpu/nvidia/nets/gmflow/propagation.cuh"

namespace kirari::gpu::cuda {
namespace {

namespace gp = gmflow_propagation;
namespace cn = conv_native;
using gp::kD, gp::kLds, gp::kPairs, gp::kRows, gp::kSteps, gp::kThreads;

static_assert(kD == onnx::kGmflowModel);

struct ProjectionParams {
  const __half* in = nullptr;  // [2][tokens][128]
  __half* out = nullptr;
  const uint4* w = nullptr;     // 128 outputs packed for the mma
  const float* bias = nullptr;  // of the 128 outputs
  long tokens = 0;              // of an image
};

// out = W · in + bias over 64 tokens of an image (blockIdx.y), 16 per warp, sums in f32. The tokens in shared
// memory, the weights read from L1.
__global__ void __launch_bounds__(kThreads) projection_kernel(ProjectionParams p) {
  __shared__ __align__(16) __half s[kRows * kLds];
  const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
  const long first = static_cast<long>(blockIdx.x) * kRows, image = static_cast<long>(blockIdx.y) * p.tokens;
  const __half* const in = p.in + image * kD;
  const int chunk = static_cast<int>(threadIdx.x) & 15;
  for (int row = static_cast<int>(threadIdx.x) >> 4; row < kRows; row += kThreads / 16) {
    const bool ok = first + row < p.tokens;
    cn::cp_async16(cn::smem_u32(s + row * kLds + chunk * 8), ok ? in + (first + row) * kD + chunk * 8 : in,
                   ok);
  }
  gp::cp_async_commit();
  gp::cp_async_wait<0>();
  __syncthreads();
  cn::Frag<cn::Acc::kF16> acc[2 * kPairs];
#pragma unroll
  for (int nt = 0; nt < 2 * kPairs; ++nt) acc[nt].clear();
  const std::uint32_t base =
      cn::smem_u32(s) + static_cast<std::uint32_t>(((warp * 16 + (lane & 15)) * kLds + (lane >> 4) * 8) * 2);
#pragma unroll
  for (int ks = 0; ks < kSteps; ++ks) {
    std::uint32_t a[4];
    cn::ldmatrix4(a, base + static_cast<std::uint32_t>(ks * 32));
#pragma unroll
    for (int np = 0; np < kPairs; ++np) {
      const uint4 b = __ldg(p.w + (ks * kPairs + np) * 32 + lane);
      acc[2 * np].mma(a, b.x, b.y);
      acc[2 * np + 1].mma(a, b.z, b.w);
    }
  }
  __syncthreads();  // the input tile is no longer read: it receives the output
  const int g = lane >> 2, t = lane & 3;
#pragma unroll
  for (int nt = 0; nt < 2 * kPairs; ++nt)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float2 v = acc[nt].pair(h), b = __ldg(reinterpret_cast<const float2*>(p.bias + nt * 8 + 2 * t));
      *reinterpret_cast<__half2*>(s + (warp * 16 + g + 8 * h) * kLds + nt * 8 + 2 * t) =
          cn::to_half2(v.x + b.x, v.y + b.y);
    }
  __syncthreads();
  __half* const out = p.out + image * kD;
  for (int row = static_cast<int>(threadIdx.x) >> 4; row < kRows; row += kThreads / 16) {
    if (first + row >= p.tokens) continue;
    *reinterpret_cast<uint4*>(out + (first + row) * kD + chunk * 8) =
        *reinterpret_cast<const uint4*>(s + row * kLds + chunk * 8);
  }
}

// The kernels read and write the tokens by 16 bytes (cp.async, uint4): a buffer offset in a shared workspace
// must stay aligned.
bool aligned16(const void* p) {
  return reinterpret_cast<std::uintptr_t>(p) % 16 == 0;
}

// The weights [128][128] ([output][input]) in FP16 in the order of the B fragments of the m16n8k16 mma: k
// step (16 inputs), pair of n8 tiles, lane; b0 = inputs 2t and 2t + 1 of output 8 · tile + g, b1 = inputs 2t
// + 8 and 2t + 9.
std::vector<std::uint32_t> pack(const std::vector<float>& w) {
  std::vector<std::uint32_t> out;
  const auto bits = [&](int row, int k) -> std::uint32_t {
    return __half_as_ushort(__float2half_rn(w[static_cast<std::size_t>(row) * kD + k]));
  };
  for (int ks = 0; ks < kSteps; ++ks)
    for (int np = 0; np < kPairs; ++np)
      for (int lane = 0; lane < 32; ++lane) {
        const int g = lane >> 2, t = lane & 3, k0 = ks * 16 + 2 * t;
        for (int j = 0; j < 2; ++j) {
          const int row = (2 * np + j) * 8 + g;
          out.push_back(bits(row, k0) | (bits(row, k0 + 1) << 16U));
          out.push_back(bits(row, k0 + 8) | (bits(row, k0 + 9) << 16U));
        }
      }
  return out;
}

struct Projection {
  DeviceBuffer w, bias;

  bool upload(const onnx::GmflowProjection& p, std::string& error) {
    if (p.weights.size() != static_cast<std::size_t>(kD) * kD || p.bias.size() != kD) {
      error = "GMFlow: propagation weights or bias";
      return false;
    }
    const auto packed = pack(p.weights);
    cudaError_t e = w.upload(packed.data(), packed.size() * sizeof(std::uint32_t));
    if (e == cudaSuccess) e = bias.upload(p.bias.data(), p.bias.size() * sizeof(float));
    if (e == cudaSuccess) return true;
    error = std::string("GMFlow: propagation weights: ") + cudaGetErrorString(e);
    return false;
  }

  cudaError_t project(cudaStream_t stream, const void* input, void* out, long pixels) const {
    const ProjectionParams p{.in = static_cast<const __half*>(input),
                             .out = static_cast<__half*>(out),
                             .w = w.as<const uint4>(),
                             .bias = bias.as<const float>(),
                             .tokens = pixels};
    const dim3 grid(static_cast<unsigned>((pixels + kRows - 1) / kRows), 2);
    projection_kernel<<<grid, kThreads, 0, stream>>>(p);
    return cudaGetLastError();
  }
};

class PropagationNet final : public GmflowPropagationNet {
 public:
  bool build(const onnx::GmflowPropagation& weights, std::string& error) {
    return q_.upload(weights.query, error) && k_.upload(weights.keys, error);
  }

  cudaError_t project(cudaStream_t stream, const void* features, long pixels, bool global, void* query,
                      void* keys) const override {
    if (pixels < 1 || pixels > std::numeric_limits<long>::max() / (2 * kD) || features == nullptr ||
        query == nullptr || keys == nullptr || features == query || features == keys || keys == query ||
        !aligned16(features) || !aligned16(query) || !aligned16(keys))
      return cudaErrorInvalidValue;
    if (const auto e = q_.project(stream, features, query, pixels); e != cudaSuccess) return e;
    return k_.project(stream, global ? query : features, keys, pixels);
  }

 private:
  Projection q_, k_;
};

}  // namespace

std::unique_ptr<GmflowPropagationNet> GmflowPropagationNet::create(const onnx::GmflowPropagation& weights,
                                                                   std::string& error) {
  auto net = std::make_unique<PropagationNet>();
  if (!net->build(weights, error)) return nullptr;
  return net;
}

}  // namespace kirari::gpu::cuda
