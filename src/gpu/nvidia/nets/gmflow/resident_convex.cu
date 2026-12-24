// GMFlow's convex upsampling through the kernels that keep one block per SM, from the RTX 30 on
// (docs/cuda-kernels.md). The 3 × 3 of the mask reads the 128 features and the flow: the resident Winograd
// takes the features (kernels/conv/net.h), and nets/gmflow/convex_mask.cuh all the rest. One direction after
// the other, so that the hidden layer of only one is in the L2.
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/net.h"
#include "gpu/nvidia/nets/gmflow/convex_mask.cuh"
#include "gpu/nvidia/nets/gmflow/laid_out.cuh"
#include "gpu/nvidia/nets/gmflow/net.h"

namespace kirari::gpu::cuda {
namespace {

using namespace gmflow_convex;
using gmflow::at, gmflow::halves, gmflow::put, gmflow::Words;

constexpr int kInputs = kFeatures + 2;  // of the 3 × 3: the flow comes first

// The channel of the hidden layer for the column n of the products (nets/gmflow/convex_mask.cuh): the sixteen
// bytes that a lane reads are two columns of four consecutive n8 tiles.
constexpr int hidden_channel(int n) {
  const int tile = n / 8;
  return 32 * (tile / 4) + 8 * (n % 8 / 2) + 2 * (tile % 4) + n % 2;
}
// The logit for the column n: a lane has the nine of four consecutive pixels of a cell.
constexpr int logit_channel(int n) {
  const int mine = 2 * (n / 8) + n % 2;
  return mask_channel(mine / kFactor, kFactor * (n % 8 / 2) + mine % kFactor);
}

Words mask_words(const onnx::GmflowUpsampler& from) {
  Words out;
  for (int k = 0; k < kHidden / 16; ++k)
    for (int n = 0; n < kNeighbors; ++n)
      put(out, n, k, [&](int to, int in) {
        return from.mask.weights[at(logit_channel(to) * kHidden + hidden_channel(in))];
      });
  const auto flow = [&](int to, int tap, int axis) {
    return from.first.weights[at((hidden_channel(to) * kNeighbors + tap) * kInputs + axis)];
  };
  for (int n = 0; n < kHidden / 16; ++n)
    put(out, n, 0, [&](int to, int in) { return flow(to, in / 2, in % 2); });
  for (int n = 0; n < kHidden / 8; n += 4)
    for (int lane = 0; lane < 32; ++lane)
      for (int tile = n; tile < n + 4; ++tile) {
        const int to = 8 * tile + lane / 4;
        out.push_back(lane % 4 == 0 ? halves(flow(to, 8, 0), flow(to, 8, 1)) : 0U);
      }
  for (int n = 0; n < kChannels; n += 16)
    for (int lane = 0; lane < 4; ++lane)
      for (const int to : {n, n + 8})
        for (int i = 0; i < 2; ++i)
          out.push_back(std::bit_cast<std::uint32_t>(from.mask.bias[at(logit_channel(to + 2 * lane + i))]));
  return out;
}

class ResidentConvex final : public GmflowConvexNet {
 public:
  ResidentConvex(int height, int width) : grid_{height, width} {}

  bool build(const onnx::GmflowUpsampler& from, const bands::Card& card, std::string& error) {
    std::vector<float> features;
    features.reserve(at(kHidden * kNeighbors * kFeatures));
    for (std::size_t i = 0; i < from.first.weights.size(); i += kInputs)
      features.insert(features.end(), from.first.weights.begin() + static_cast<std::ptrdiff_t>(i) + 2,
                      from.first.weights.begin() + static_cast<std::ptrdiff_t>(i) + kInputs);
    first_ = resident::make_unit({.cin = kFeatures,
                                  .cout = kHidden,
                                  .weights = &features,
                                  .bias = &from.first.bias,
                                  .ih = grid_.height,
                                  .iw = grid_.width,
                                  .ow = grid_.width},
                                 card, nullptr, error);
    if (!first_) return false;
    blocks_ = card.sms;
    const Words words = mask_words(from);
    cudaError_t result = weights_.upload(words.data(), words.size() * 4);
    if (result == cudaSuccess)
      result = cudaFuncSetAttribute(expand_masked, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(kConvexBytes));
    if (result == cudaSuccess) return true;
    static_cast<void>(cudaGetLastError());
    error = std::string("convex upsampling: ") + cudaGetErrorString(result);
    return false;
  }

  std::int64_t workspace_bytes() const override { return std::int64_t{grid_.pixels()} * kHidden * 2; }

  cudaError_t run(cudaStream_t stream, const void* features, const float* flow, void* workspace,
                  float* output) const override {
    const auto place = [&](const void* data, int channels) {
      const int pixel = channels * 2;
      return resident::Place{.data = const_cast<char*>(static_cast<const char*>(data)),
                             .ring = {.rows = grid_.height, .origin = 0},
                             .at = {.row = grid_.width * pixel, .pixel = pixel, .piece = 16}};
    };
    const std::int64_t cells = grid_.pixels();
    for (int direction = 0; direction < 2; ++direction) {
      const auto* const from = static_cast<const char*>(features) + direction * cells * kFeatures * 2;
      first_->launch(stream, place(from, kFeatures), nullptr, place(workspace, kHidden), {0, grid_.height});
      expand_masked<<<blocks_, gmflow::kThreads, kConvexBytes, stream>>>(
          {.hidden = static_cast<const uint4*>(workspace),
           .flow = reinterpret_cast<const float2*>(flow) + direction * cells,
           .weights = weights_.as<const uint4>(),
           .out = reinterpret_cast<uint4*>(output + direction * 2 * kSubpixels * cells),
           .grid = grid_});
    }
    return cudaGetLastError();
  }

 private:
  Grid grid_;
  int blocks_ = 0;
  std::unique_ptr<resident::Unit> first_;
  DeviceBuffer weights_;
};

}  // namespace

std::unique_ptr<GmflowConvexNet> make_resident_convex(const onnx::GmflowUpsampler& weights, int height,
                                                      int width, const bands::Card& card,
                                                      std::string& error) {
  auto net = std::make_unique<ResidentConvex>(height, width);
  if (!net->build(weights, card, error)) return nullptr;
  return net;
}

}  // namespace kirari::gpu::cuda
