// GMFlow's global matching and the propagation of its flow through the kernels that keep one block per SM,
// from the RTX 30 on (docs/cuda-kernels.md): the tokens in 8 bits (nets/gmflow/global_tokens.cuh), then their
// softmax against a whole image (nets/gmflow/global_sums.cuh).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/bands.h"
#include "gpu/nvidia/nets/gmflow/global_sums.cuh"
#include "gpu/nvidia/nets/gmflow/global_tokens.cuh"
#include "gpu/nvidia/nets/gmflow/laid_out.cuh"
#include "gpu/nvidia/nets/gmflow/net.h"

namespace kirari::gpu::cuda {
namespace {

using namespace gmflow;

constexpr int kModel = onnx::kGmflowModel, kImages = 2;
constexpr float kScore = 1.4426950408889634F / 11.313708498984761F;  // log2(e) / √128

// The score whose exponential is one, in powers of two. The largest scores of the rows go from 55 to 128 in a
// matching and from −2 to 46 in a propagation, on real frames as on black, white, noise, stripes, a ramp or a
// cut: a float leaves them 70 more on either side, and 84.
constexpr float kMatchReference = 86.F, kFlowReference = 16.F;

// The end of a pass and its start, in tiles of keys.
constexpr Costs kGlobalCosts{.finish = .6, .cut = .3, .least = 1};

class ResidentGlobal final : public GmflowGlobalNet {
 public:
  ResidentGlobal(int height, int width)
      : count_(height * width), width_(width), tiles_((count_ + kTile - 1) / kTile) {}

  bool build(const onnx::GmflowPropagation& weights, const bands::Card& card, std::string& error) {
    cudaError_t result = project(weights);
    if (result == cudaSuccess) result = tables(card);
    if (result == cudaSuccess) return true;
    static_cast<void>(cudaGetLastError());
    error = std::string("GMFlow global matching: ") + cudaGetErrorString(result);
    return false;
  }

  std::size_t scratch_bytes() const override { return at(kImages * tiles_) * (kPackedBytes + kKeyTileBytes); }

  cudaError_t match(cudaStream_t stream, const void* tokens, void* scratch, void* out) const override {
    return launch<true>(stream, tokens, nullptr, scratch, out);
  }
  cudaError_t propagate(cudaStream_t stream, const void* tokens, const void* flow, void* scratch,
                        void* out) const override {
    return launch<false>(stream, tokens, flow, scratch, out);
  }

 private:
  // The keys are a projection of the queries, q = Wq · x + bq then k = Wk · q + bk: here both come from the
  // tokens. Of the offsets, only bq · k is not the same for a whole row of scores.
  cudaError_t project(const onnx::GmflowPropagation& from) {
    const std::vector<float> keys =
        product(from.keys.weights.data(), from.query.weights.data(), kModel, kModel, kModel);
    Words words;
    for (const std::vector<float>* w : {&from.query.weights, &keys})
      for (int outputs = 0; outputs < kModel; outputs += 64)
        for (int k = 0; k < kModel / 16; ++k)
          for (int n = outputs / 16; n < outputs / 16 + 4; ++n)
            put(words, n, k, [&](int to, int in) { return (*w)[at(to * kModel + in)]; });
    if (const auto e = weights_.upload(words.data(), words.size() * 4); e != cudaSuccess) return e;
    return offset_.upload(from.query.bias.data(), at(kModel) * sizeof(float));
  }

  cudaError_t tables(const bands::Card& card) {
    const Shares s = share(std::vector<int>(at(kImages * ((tiles_ + kWarps - 1) / kWarps)), tiles_),
                           kGlobalCosts, card.sms);
    Book book;
    blocks_ = static_cast<int>(s.blocks.size());
    blocks_at_ = book.add(s.blocks);
    parts_at_ = book.add(s.parts);
    if (const auto e = book.send(book_); e != cudaSuccess) return e;
    if (const auto e = left_.allocate(at(blocks_) * kLeftBytes); e != cudaSuccess) return e;
    const std::size_t flags = at(blocks_ * kWarps) * sizeof(unsigned);
    if (const auto e = ready_.allocate(flags); e != cudaSuccess) return e;
    return cudaMemset(ready_.as<void>(), 0, flags);
  }

  template <typename T>
  const T* table(std::size_t from) const {
    return reinterpret_cast<const T*>(book_.as<const std::byte>() + from);
  }

  template <bool kMatches>
  cudaError_t launch(cudaStream_t stream, const void* tokens, const void* flow, void* scratch,
                     void* out) const {
    auto* const k = static_cast<uint4*>(scratch);
    auto* const q = k + at(kImages * tiles_) * (kKeyTileBytes / 16);
    const auto* const flows = static_cast<const float2*>(flow);
    pack_tokens<!kMatches>
        <<<dim3(static_cast<unsigned>(tiles_), kImages), kThreads, kGlobalTokensBytes<!kMatches>, stream>>>(
            {.tokens = static_cast<const uint4*>(tokens),
             .q = q,
             .k = k,
             .flow = flows,
             .weights = weights_.as<const uint4>(),
             .offset = offset_.as<const float>(),
             .count = count_,
             .width = width_,
             .score = kScore,
             .reference = kMatches ? kMatchReference : kFlowReference});
    global_sums<kMatches>
        <<<blocks_, kThreads, kGlobalBytes, stream>>>({.q = q,
                                                       .k = k,
                                                       .flow = flows,
                                                       .out = static_cast<float2*>(out),
                                                       .blocks = table<Block>(blocks_at_),
                                                       .parts = table<Part>(parts_at_),
                                                       .left = {left_.as<uint4>(), ready_.as<unsigned>()},
                                                       .tiles = tiles_,
                                                       .count = count_,
                                                       .width = width_,
                                                       .zero = 0});
    return cudaGetLastError();
  }

  int count_, width_, tiles_, blocks_ = 0;
  std::size_t blocks_at_ = 0, parts_at_ = 0;
  DeviceBuffer weights_, offset_, book_, left_, ready_;
};

}  // namespace

std::unique_ptr<GmflowGlobalNet> make_resident_global(const onnx::GmflowPropagation& weights, int height,
                                                      int width, const bands::Card& card,
                                                      std::string& error) {
  auto net = std::make_unique<ResidentGlobal>(height, width);
  if (!net->build(weights, card, error)) return nullptr;
  return net;
}

}  // namespace kirari::gpu::cuda
