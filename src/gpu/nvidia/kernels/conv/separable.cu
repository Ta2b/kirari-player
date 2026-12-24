// The launches of the separable residual layers (separable.h): the kernel of each number of channels and the
// weights packed.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/kernels/conv/separable.cuh"
#include "gpu/nvidia/kernels/conv/separable.h"

namespace kirari::gpu::cuda {
namespace {

struct Make {
  int channels = 0;
  Both<void(separable::Params)> kernel{};
  std::vector<uint2> (*packed)(const RifeNativeConv&) = nullptr;
};

// The scale of the residual goes into the products and the biases.
template <int C>
std::vector<uint2> packed(const RifeNativeConv& layer) {
  const auto half = [](float v) -> std::uint32_t { return __half_as_ushort(__float2half_rn(v)); };
  const auto at = [](int i) { return static_cast<std::size_t>(i); };
  return separable::pack<C>(
      [&](int channel, int tap) { return half(layer.depth[at(channel * 9 + tap)]); },
      [&](int output, int input) {
        return half(layer.weights[at(output * C + input)] * layer.scale[at(output)]);
      },
      [&](int output) { return half(layer.bias[at(output)] * layer.scale[at(output)]); });
}

template <int C>
constexpr Make make() {
  return {
      .channels = C, .kernel = {separable::layer<C, true>, separable::layer<C, false>}, .packed = packed<C>};
}

const Make* make_for(int channels) {
  static const std::array<Make, 2> kMakes{make<48>(), make<64>()};
  const auto found = std::ranges::find(kMakes, channels, &Make::channels);
  return found == kMakes.end() ? nullptr : &*found;
}

class Loaded final : public Separable {
 public:
  explicit Loaded(const Make& make) : make_(make) {}

  cudaError_t load(const RifeNativeConv& layer, int height, int width, int images, cudaStream_t stream) {
    Card card;
    if (const cudaError_t error = read_card(card); error != cudaSuccess) return error;
    blocks_ = card.sms;
    separable::cut(params_, height, width, images, 2 * make_.channels, blocks_);
    params_.slope = layer.slope.front();
    const std::vector<uint2> words = make_.packed(layer);
    if (const cudaError_t error = weights_.upload(words.data(), words.size() * sizeof(uint2), stream);
        error != cudaSuccess)
      return error;
    params_.w = weights_.as<const uint2>();
    return cudaSuccess;
  }

  cudaError_t run(cudaStream_t stream, const void* in, void* out, const Dead& dead) const override {
    separable::Params p = params_;
    p.in = static_cast<const char*>(in);
    p.out = static_cast<char*>(out);
    p.dead = dead;
    make_.kernel.of(dead)<<<static_cast<unsigned>(blocks_), separable::kThreads, 0, stream>>>(p);
    return cudaGetLastError();
  }

 private:
  Make make_;
  int blocks_ = 1;
  separable::Params params_;
  DeviceBuffer weights_;
};

}  // namespace

bool Separable::takes(const RifeNativeConv& layer) {
  return !layer.depth.empty() && layer.cin == layer.cout && make_for(layer.cin) != nullptr &&
         !layer.transposed && layer.stride == 1 && !layer.scale.empty() && !layer.slope.empty() &&
         layer.slope.front() <= 1.F &&
         std::ranges::all_of(layer.slope, [&](float s) { return s == layer.slope.front(); });
}

std::unique_ptr<Separable> Separable::create(const RifeNativeConv& layer, int height, int width, int images,
                                             cudaStream_t stream, cudaError_t& error) {
  if (height <= 0 || width <= 0 || images <= 0 || !takes(layer)) {
    error = cudaErrorInvalidValue;
    return nullptr;
  }
  auto made = std::make_unique<Loaded>(*make_for(layer.cin));
  error = made->load(layer, height, width, images, stream);
  return error == cudaSuccess ? std::move(made) : nullptr;
}

}  // namespace kirari::gpu::cuda
