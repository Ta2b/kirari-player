// The launches of the last convolutions of a block (plain.h): the kernel of each number of channels and the
// weights packed.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/kernels/conv/plain.cuh"
#include "gpu/nvidia/kernels/conv/plain.h"

namespace kirari::gpu::cuda {
namespace {

struct Make {
  int channels = 0, eights = 0;  // of inputs, of outputs
  Both<void(plain::Params)> kernel{};
  std::vector<uint2> (*packed)(const RifeNativeConv&, std::span<const int> order) = nullptr;
};

template <int C, int Eights>
std::vector<uint2> packed(const RifeNativeConv& layer, std::span<const int> order) {
  const auto half = [&](const std::vector<float>& of, int each, int half, int at) -> std::uint32_t {
    const int output = order[static_cast<std::size_t>(half)];
    return output < 0 ? 0U
                      : __half_as_ushort(__float2half_rn(of[static_cast<std::size_t>(output * each + at)]));
  };
  return plain::pack<C, Eights>(
      [&](int to, int tap, int input) { return half(layer.weights, 9 * C, to, tap * C + input); },
      [&](int to) { return half(layer.bias, 1, to, 0); });
}

template <int C, int Eights>
constexpr Make make() {
  return {.channels = C,
          .eights = Eights,
          .kernel = {plain::layer<C, Eights, true>, plain::layer<C, Eights, false>},
          .packed = packed<C, Eights>};
}

const Make* make_for(const RifeNativeConv& layer, std::span<const int> order) {
  static const std::array<Make, 3> kMakes{make<48, 1>(), make<64, 2>(), make<96, 2>()};
  if (layer.transposed || layer.stride != 1 || !layer.depth.empty() || !layer.scale.empty() ||
      !layer.slope.empty() || std::ranges::any_of(order, [&](int o) { return o >= layer.cout; }))
    return nullptr;
  const auto found = std::ranges::find_if(kMakes, [&](const Make& m) {
    return m.channels == layer.cin && static_cast<std::size_t>(m.eights) * 8U == order.size();
  });
  return found == kMakes.end() ? nullptr : &*found;
}

class Loaded final : public Plain {
 public:
  explicit Loaded(const Make& make) : make_(make) {}

  cudaError_t load(const RifeNativeConv& layer, std::span<const int> order, int height, int width, int images,
                   cudaStream_t stream) {
    Card card;
    if (const cudaError_t error = read_card(card); error != cudaSuccess) return error;
    blocks_ = card.sms;
    params_.height = height;
    params_.width = width;
    params_.strips = (width + plain::kAcross - 1) / plain::kAcross;
    params_.by_strips = residual::inverse(params_.strips);
    params_.out_row = width * make_.eights * 16;
    params_.next_out = static_cast<long>(height) * params_.out_row;
    params_.shares = share_strips(images * params_.strips, height, blocks_ * plain::kWarps / make_.eights, 2);
    const std::vector<uint2> words = make_.packed(layer, order);
    const cudaError_t error = weights_.upload(words.data(), words.size() * sizeof(uint2), stream);
    params_.w = weights_.as<const uint2>();
    return error;
  }

  cudaError_t run(cudaStream_t stream, const void* in, const Gaps& gaps, void* out,
                  const Dead& dead) const override {
    plain::Params p = params_;
    p.in = static_cast<const char*>(in);
    p.out = static_cast<char*>(out);
    p.in_row = (p.width + gaps.pixels) * make_.channels * 2;
    p.next_in = static_cast<long>(p.height + gaps.rows) * p.in_row;
    p.dead = dead;
    make_.kernel.of(dead)<<<static_cast<unsigned>(blocks_), plain::kThreads, 0, stream>>>(p);
    return cudaGetLastError();
  }

 private:
  Make make_;
  int blocks_ = 1;
  plain::Params params_;
  DeviceBuffer weights_;
};

}  // namespace

std::unique_ptr<Plain> Plain::create(const RifeNativeConv& layer, std::span<const int> order, int height,
                                     int width, int images, cudaStream_t stream, cudaError_t& error) {
  const Make* const make = make_for(layer, order);
  if (height <= 0 || width <= 0 || images <= 0 || make == nullptr) {
    error = cudaErrorInvalidValue;
    return nullptr;
  }
  auto made = std::make_unique<Loaded>(*make);
  error = made->load(layer, order, height, width, images, stream);
  return error == cudaSuccess ? std::move(made) : nullptr;
}

}  // namespace kirari::gpu::cuda
