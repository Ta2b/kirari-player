// The launches of the assembly (assembly.h): the kernel of each block and its weights.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/nets/tfix/assembly.cuh"
#include "gpu/nvidia/nets/tfix/assembly.h"

namespace kirari::gpu::cuda::tfix {
namespace {

struct Make {
  int inputs = 0, outputs = 0, shared = 0;
  Both<void(assembly::Params)> kernel{};
  std::vector<std::uint32_t> (*packed)(const RifeNativeConv&) = nullptr;
};

template <int Level>
std::vector<std::uint32_t> packed(const RifeNativeConv& conv) {
  return assembly::pack<Level>(
      [&](int output, int tap, int input) {
        return conv.weights[static_cast<std::size_t>((output * 9 + tap) * conv.cin + input)];
      },
      [&](int output) { return conv.bias[static_cast<std::size_t>(output)]; });
}

template <int Level>
constexpr Make make() {
  using S = assembly::Shape<Level>;
  return {.inputs = S::kFirst ? kernels::kTfixX0 : kernels::kTfixX,
          .outputs = S::kOutputs,
          .shared = S::kShared,
          .kernel = {assembly::assemble<Level, true>, assembly::assemble<Level, false>},
          .packed = packed<Level>};
}

class Loaded final : public Assembly {
 public:
  Loaded(int block, const Make& make) : block_(static_cast<std::size_t>(block)), make_(make) {}

  cudaError_t load(const RifeNativeConv& conv, cudaStream_t stream) {
    Card card;
    if (const cudaError_t error = read_card(card); error != cudaSuccess) return error;
    if (const cudaError_t error = allow_shared(make_.kernel, make_.shared); error != cudaSuccess)
      return error;
    sms_ = card.sms;
    slope_ = conv.slope.front();
    const std::vector<std::uint32_t> weights = make_.packed(conv);
    return weights_.upload(weights.data(), weights.size() * sizeof(std::uint32_t), stream);
  }

  cudaError_t run(cudaStream_t stream, const Places& places, int first, int supports, void* out,
                  const Dead& dead) const override {
    assembly::Params p;
    p.table = places.table;
    p.first = first;
    p.supports = supports;
    const BlockFlow& own = places.flows[block_];
    assembly::cut(p, own.height, own.width);
    if (block_ > 0) {
      const Centre& centre = places.centre[block_ - 1];
      p.centre = centre.points + 16;  // after the column of zeros
      p.centre_row = centre.row;
      p.before = places.flows[block_ - 1];
      p.down = static_cast<float>(p.before.height) / static_cast<float>(p.height);
      p.across = static_cast<float>(p.before.width) / static_cast<float>(p.width);
      p.flow = own.given;
    }
    const long image = static_cast<long>(p.oh) * p.ow * make_.outputs * static_cast<int>(sizeof(__half));
    p.out = static_cast<char*>(out) - first * image;  // the kernel counts from the first support of all
    p.w = weights_.as<const uint4>();
    p.slope = slope_;
    p.dead = dead;
    const int blocks = std::min(sms_, p.supports * p.wides * p.oh);
    make_.kernel.of(dead)<<<static_cast<unsigned>(blocks), assembly::kThreads,
                            static_cast<std::size_t>(make_.shared), stream>>>(p);
    return cudaGetLastError();
  }

 private:
  std::size_t block_;
  Make make_;
  int sms_ = 1;
  float slope_ = 1.F;
  DeviceBuffer weights_;
};

}  // namespace

std::unique_ptr<Assembly> Assembly::create(int block, const RifeNativeConv& conv, cudaStream_t stream,
                                           cudaError_t& error) {
  static const std::array<Make, kernels::kTfixLevels> kMakes{make<0>(), make<1>(), make<2>()};
  error = cudaErrorInvalidValue;
  if (block < 0 || block >= kernels::kTfixLevels) return nullptr;
  const Make& make = kMakes[static_cast<std::size_t>(block)];
  if (conv.cin != make.inputs || conv.cout != make.outputs || conv.transposed || conv.stride != 2 ||
      !conv.scale.empty() || conv.slope.empty() || conv.slope.front() > 1.F ||
      std::ranges::any_of(conv.slope, [&](float s) { return s != conv.slope.front(); }))
    return nullptr;
  auto assembly = std::make_unique<Loaded>(block, make);
  error = assembly->load(conv, stream);
  return error == cudaSuccess ? std::move(assembly) : nullptr;
}

}  // namespace kirari::gpu::cuda::tfix
