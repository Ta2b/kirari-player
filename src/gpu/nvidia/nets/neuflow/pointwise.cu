// The 1 × 1 convolutions of the native NeuFlow (nets/neuflow/pointwise.h).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/nvidia/kernels/conv/plan.h"
#include "gpu/nvidia/nets/gmflow/backbone.cuh"
#include "gpu/nvidia/nets/neuflow/pointwise.h"

namespace kirari::gpu::cuda::neuflow {
namespace {

namespace gb = gmflow_backbone;
namespace cn = conv_native;

constexpr int kTile = 64;  // inputs of a slice, outputs of a block
constexpr int kRows = 1;
constexpr int kHigh = gb::kWarps * kRows;
using G = cn::Geometry<1, 1, kRows>;
constexpr int kStride = (kTile + 8) * static_cast<int>(sizeof(__half));
constexpr int kShared = std::max(G::kIR * G::kIC * kStride, kHigh* gb::kTW* kStride + gb::kReduceBytes);
static_assert(kShared <= 48 * 1024);

}  // namespace

bool Pointwise::build(const onnx::GmflowConv& conv, int height, int width, cudaStream_t stream,
                      std::string& error) {
  const auto count = static_cast<std::size_t>(conv.cin) * static_cast<std::size_t>(conv.cout);
  if (conv.kernel != 1 || conv.cin % kTile != 0 || conv.cout % kTile != 0 || conv.weights.size() != count ||
      conv.bias.size() != static_cast<std::size_t>(conv.cout) || height < 1 || width < 1) {
    error = "1 × 1 convolution";
    return false;
  }
  cin_ = conv.cin, cout_ = conv.cout, height_ = height, width_ = width;
  cn::Dense dense{.cout = conv.cout, .taps = 1, .cin = conv.cin, .w = {}, .bias = {}};
  dense.w.reserve(count);
  for (const float w : conv.weights) dense.w.push_back(__float2half_rn(w));
  const std::vector<std::uint32_t> packed = cn::packed_weights(dense, kTile);
  cudaError_t result = weights_.upload(packed.data(), packed.size() * sizeof(std::uint32_t), stream);
  if (result == cudaSuccess)
    result = bias_.upload(conv.bias.data(), conv.bias.size() * sizeof(float), stream);
  if (result == cudaSuccess) return true;
  static_cast<void>(cudaGetLastError());
  error = std::string("weights: ") + cudaGetErrorString(result);
  return false;
}

cudaError_t Pointwise::run(cudaStream_t stream, const void* in, void* out) const {
  const gb::Params params{.in = static_cast<const __half*>(in),
                          .in_ld = cin_,
                          .ih = height_,
                          .iw = width_,
                          .out = static_cast<__half*>(out),
                          .out_ld = cout_,
                          .oh = height_,
                          .ow = width_,
                          .w = weights_.as<const uint4>(),
                          .bias = bias_.as<const float>(),
                          .cin = cin_};
  const dim3 grid(static_cast<unsigned>((width_ + gb::kTW - 1) / gb::kTW),
                  static_cast<unsigned>((height_ + kHigh - 1) / kHigh), static_cast<unsigned>(cout_ / kTile));
  gb::conv_kernel<kTile, kTile, 1, 1, kRows, gb::In::kPlain, gb::Acc::kF32>
      <<<grid, gb::kThreads, kShared, stream>>>(params);
  return cudaGetLastError();
}

}  // namespace kirari::gpu::cuda::neuflow
