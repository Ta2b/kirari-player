// The heads of the blocks (head.h): the kernel of each number of inputs, the blocks of a launch, the
// weights packed. Measured on an L4 (docs/cuda-kernels.md, "Second convolutions and heads").
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <memory>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/nets/rife/head.cuh"
#include "gpu/nvidia/nets/rife/head.h"
#include "gpu/nvidia/nets/rife/head_direct.cuh"

namespace kirari::gpu::cuda::rife {
namespace {

constexpr int kOutputs = 52, kWithoutFeatures = 20;

// --- Kernels ---

struct Make {
  int inputs = 0, threads = 0;
  std::vector<Head::Gives> gives;
  int (*shared)(bool turing) = nullptr;
  void (*cut)(head::Params&, int height, int width) = nullptr;
  // How many blocks for these SMs, and their slices.
  int (*spread)(head::Params&, int sms) = nullptr;
  Both<void(head::Params)> kernel{};
  std::vector<std::uint32_t> (*packed)(const RifeNativeConv&) = nullptr;
};

// Zeros for the outputs that a network without features does not have.
auto weight_of(const RifeNativeConv& layer) {
  return [&layer](int output, int row, int column, int input) {
    const auto at = static_cast<std::size_t>(((output * 4 + row) * 4 + column) * layer.cin + input);
    return output < layer.cout ? layer.weights[at] : 0.F;
  };
}
auto bias_of(const RifeNativeConv& layer) {
  return [&layer](int output) {
    return output < layer.cout ? layer.bias[static_cast<std::size_t>(output)] : 0.F;
  };
}

// Flow: without the features, the first slice of the outputs. By Winograd:
template <int Cin, bool Last, bool Flow = false>
Make fine() {
  static_assert(!Last || !Flow);
  return {
      .inputs = Cin,
      .threads = head::kThreads,
      .gives = {Last   ? Head::Gives::kMotion
                : Flow ? Head::Gives::kFlow
                       : Head::Gives::kTables},
      .shared = head::Shape<Cin>::shared,
      .cut = head::cut,
      .spread =
          [](head::Params& p, int sms) {
            if (Last || Flow) return p.end[0] = p.end[1] = p.end[2] = std::min(sms, p.units);
            // The flow and the mask make ten tiles of a cell, each half of the features eight.
            const int blocks = std::min(std::max(sms, 3), 3 * p.units);
            p.end[0] = std::max((blocks * 10 + 13) / 26, 1);
            p.end[1] = p.end[0] + (blocks - p.end[0]) / 2;
            return p.end[2] = blocks;
          },
      .kernel = {head::head<Cin, Last, head::Acc::kF16, true>, head::head<Cin, Last, head::Acc::kF16, false>},
      .packed =
          [](const RifeNativeConv& layer) {
            return head::pack<Cin, Last>(weight_of(layer), bias_of(layer));
          }};
}
// The products as they are, in f32: the noise of the coarse blocks grows through the network.
template <int Cin, int Parts, bool Flow = false>
Make coarse() {
  using S = head::direct::Shape<Cin, head::Acc::kF32, Parts>;
  using Gives = Head::Gives;
  static_assert(!Flow || S::kSlices == 2);
  return {.inputs = Cin,
          .threads = head::direct::kThreads,
          .gives = Flow ? std::vector{Gives::kFlow} : std::vector{Gives::kTables, Gives::kAdded},
          .shared = [](bool) { return S::kShared; },
          .cut = head::direct::cut,
          .spread =
              [](head::Params& p, int sms) {
                constexpr int kSlices = Flow ? 1 : S::kSlices;
                const int blocks = std::min(std::max(sms, kSlices), kSlices * p.units);
                p.end[0] = Flow ? 0 : blocks / kSlices;
                return blocks;
              },
          .kernel = {head::direct::head<Cin, head::Acc::kF32, Parts, true>,
                     head::direct::head<Cin, head::Acc::kF32, Parts, false>},
          .packed =
              [](const RifeNativeConv& layer) {
                return head::direct::pack<Cin, Parts>(weight_of(layer), bias_of(layer));
              }};
}

const Make* make_for(int inputs, Head::Gives gives) {
  static const std::array<Make, 9> kMakes{
      fine<32, true>(),        fine<64, false>(),      coarse<96, 1>(),
      coarse<128, 2>(),        coarse<192, 2>(),       coarse<96, 2, true>(),
      fine<64, false, true>(), coarse<128, 2, true>(), coarse<192, 2, true>()};
  const auto found = std::ranges::find_if(kMakes, [&](const Make& m) {
    return m.inputs == inputs && std::ranges::find(m.gives, gives) != m.gives.end();
  });
  return found == kMakes.end() ? nullptr : &*found;
}

// --- Layer ---

class Loaded final : public Head {
 public:
  Loaded(const Make& make, Gives gives, int height, int width) : make_(make), last_(gives == Gives::kMotion) {
    make.cut(params_, height, width);
    params_.add = gives == Gives::kAdded;
  }

  cudaError_t load(const RifeNativeConv& layer, cudaStream_t stream) {
    Card card;
    if (const cudaError_t error = read_card(card); error != cudaSuccess) return error;
    blocks_ = make_.spread(params_, card.sms);
    shared_ = make_.shared(card.turing);
    if (const cudaError_t error = allow_shared(make_.kernel, shared_); error != cudaSuccess) return error;
    const std::vector<std::uint32_t> packed = make_.packed(layer);
    const cudaError_t error = weights_.upload(packed.data(), packed.size() * sizeof(std::uint32_t), stream);
    params_.w = weights_.as<const uint4>();
    return error;
  }

  cudaError_t run(cudaStream_t stream, const residual::Chain& in, const Dead& dead, const Tables& tables,
                  const Motion& motion) const override {
    head::Params p = params_;
    p.dead = dead;
    p.in = reinterpret_cast<const char*>(in.output());
    p.row = (p.width + in.gaps().pixels) * make_.inputs * static_cast<int>(sizeof(__half));
    if (last_) {
      p.flow = motion.flow;
      p.mask = motion.mask;
      std::ranges::transform(tables.flow, p.before, [](const FlowTable& t) {
        return head::Before{.data = static_cast<const char*>(t.data),
                            .bottom = t.height - 1,
                            .right = t.width - 1,
                            .row = t.width * 4 * static_cast<int>(sizeof(__half))};
      });
    } else {
      const auto own =
          std::ranges::find_if(tables.flow, [&](const FlowTable& t) { return t.height == 4 * p.height; });
      if (own == std::ranges::end(tables.flow)) return cudaErrorInvalidValue;
      p.flow = own->data;
      p.mask = tables.mask;
      p.features = tables.features;
    }
    auto* const kernel = make_.kernel.of(dead);
    kernel<<<static_cast<unsigned>(blocks_), make_.threads, static_cast<std::size_t>(shared_), stream>>>(p);
    return cudaGetLastError();
  }

 private:
  Make make_;
  bool last_;
  head::Params params_;
  int blocks_ = 1, shared_ = 0;
  DeviceBuffer weights_;
};

}  // namespace

std::unique_ptr<Head> Head::create(const RifeNativeConv& layer, Gives gives, int height, int width,
                                   cudaStream_t stream, cudaError_t& error) {
  const Make* const make = make_for(layer.cin, gives);
  const bool plain = layer.transposed && layer.stride == 2 && layer.slope.empty() && layer.scale.empty() &&
                     (layer.cout == kOutputs || (gives == Gives::kFlow && layer.cout >= kWithoutFeatures));
  if (make == nullptr || !plain || height <= 0 || width <= 0) {
    error = cudaErrorInvalidValue;
    return nullptr;
  }
  auto head = std::make_unique<Loaded>(*make, gives, height, width);
  error = head->load(layer, stream);
  return error == cudaSuccess ? std::move(head) : nullptr;
}

}  // namespace kirari::gpu::cuda::rife
