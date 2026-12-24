// The chains of residual layers (residual.h): the kernel of each number of channels, the blocks of a launch,
// the weights packed and the tensors. Measured on an L4 (docs/cuda-kernels.md, "Residual layers"): the nine
// products of a pixel at 128 and 192 channels, where the precision of the image is at stake; Winograd below,
// F(2, 3) on both sides at 96, F(4, 3) on the rows at 32 and 64.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/card.h"
#include "gpu/nvidia/kernels/conv/plan.h"
#include "gpu/nvidia/kernels/conv/residual.cuh"
#include "gpu/nvidia/kernels/conv/residual.h"
#include "gpu/nvidia/kernels/conv/residual_direct.cuh"

namespace kirari::gpu::cuda::residual {
namespace {

// --- Kernels ---

struct Make {
  int channels = 0, slices = 0, threads = 0, shared = 0;
  int down = 0;  // the rows of a cell: a whole number of them has a place in the tensors
  // In f32 after the tensor cores: the scales of the residual apart, behind the biases, and beside each
  // tensor what its pixels lost.
  bool precise = false;
  void (*cut)(Params&, int height, int width, int images) = nullptr;
  Both<void(Params, Dead)> kernel{};
  Both<void(Params, Dead)> several{};  // images to a launch: null if no network asks for it
  std::vector<std::uint32_t> (*packed)(const conv_native::Dense&) = nullptr;
};

auto taps_of(const conv_native::Dense& dense) {
  return [&dense](int output, int tap, int input) { return dense.bits(output, tap, input); };
}

// Winograd on the rows, Down of them to a cell, and on the columns.
template <int Cin, int Down>
Make on_both(const Both<void(Params, Dead)>& several = {}) {
  return {.channels = Cin,
          .slices = Cin / kOutputs,
          .threads = kThreads,
          .shared = Shape<Cin, Down>::kShared,
          .down = Down,
          .cut = [](Params& p, int height, int width, int images) { cut(p, height, width, images, Down); },
          .kernel = {layer<Cin, Down, false, true>, layer<Cin, Down, false, false>},
          .several = several,
          .packed = [](const conv_native::Dense& dense) { return pack<Cin, Down>(taps_of(dense)); }};
}
template <int Cin>
Make direct_products() {
  return {.channels = Cin,
          .slices = Cin / direct::kOutputs,
          .threads = direct::kThreads,
          .shared = direct::Shape<Cin>::kShared,
          .down = direct::kDown,
          .precise = true,
          .cut = [](Params& p, int height, int width, int) { direct::cut(p, height, width); },
          .kernel = {direct::layer<Cin, true>, direct::layer<Cin, false>},
          .packed = [](const conv_native::Dense& dense) { return direct::pack<Cin>(taps_of(dense)); }};
}

const Make* make_for(int channels) {
  static const std::array<Make, 5> kMakes{
      on_both<32, 4>(), on_both<64, 4>(),
      on_both<96, 2>({layer<96, 2, true, true>, layer<96, 2, true, false>}), direct_products<128>(),
      direct_products<192>()};
  const auto found = std::ranges::find(kMakes, channels, &Make::channels);
  return found == kMakes.end() ? nullptr : &*found;
}

// The blocks that share the units of a slice, for the shortest launch: a block has an SM for itself, and its
// weights take the time of about two units.
int blocks_for(int units, int slices, int sms) {
  constexpr int kStart = 2;
  int best = 1, least = std::numeric_limits<int>::max();
  for (int blocks = 1; blocks <= units; ++blocks) {
    const int waves = (blocks * slices + sms - 1) / sms;
    const int time = waves * (kStart + (units + blocks - 1) / blocks);
    if (time < least) best = blocks, least = time;
  }
  return best;
}

// --- Chain ---

class Loaded final : public Chain {
 public:
  Loaded(const Make& make, int height, int width, int images)
      : make_(make),
        images_(images),
        kernel_(images > 1 ? make.several : make.kernel),
        row_((cells_width(width) + 2) * make.channels),
        halves_(static_cast<std::size_t>(images * (cells_height(height, make.down) + 1) + 1) *
                    static_cast<std::size_t>(row_) +
                static_cast<std::size_t>(direct::kPast * make.channels)) {
    make.cut(params_, height, width, images);
    params_.row = row_ * static_cast<int>(sizeof(__half));
  }

  cudaError_t load(std::span<const RifeNativeConv> layers, cudaStream_t stream) {
    Card card;
    if (const cudaError_t error = read_card(card); error != cudaSuccess) return error;
    const int blocks = blocks_for(params_.units, make_.slices, card.sms);
    params_.each = params_.units / blocks;
    params_.more = params_.units % blocks;
    grid_ = dim3(static_cast<unsigned>(make_.slices), static_cast<unsigned>(blocks));
    if (const cudaError_t error = allow_shared(kernel_, make_.shared); error != cudaSuccess) return error;

    std::vector<std::uint32_t> weights;
    std::vector<float> biases;
    for (const RifeNativeConv& layer : layers) {
      const conv_native::Dense dense = make_.precise ? apart(layer, biases) : together(layer, biases);
      const std::vector<std::uint32_t> packed = make_.packed(dense);
      weights.insert(weights.end(), packed.begin(), packed.end());
      slopes_.push_back(layer.slope.front());
    }
    weight_words_ = weights.size() / layers.size();
    bias_words_ = biases.size() / layers.size();
    cudaError_t error = weights_.upload(weights.data(), weights.size() * sizeof(std::uint32_t), stream);
    if (error == cudaSuccess) error = biases_.upload(biases.data(), biases.size() * sizeof(float), stream);
    for (DeviceBuffer& tensor : std::span(tensors_).first(tensors())) {
      if (error == cudaSuccess) error = tensor.allocate(halves_ * sizeof(__half));
      if (error == cudaSuccess)
        error = cudaMemsetAsync(tensor.as<void>(), 0, halves_ * sizeof(__half), stream);
    }
    return error;
  }

  __half* input() const override { return image(0); }
  const __half* output() const override { return image(slopes_.size()); }
  Gaps gaps() const override {
    return {.pixels = row_ / make_.channels - params_.width,
            .rows = cells_height(params_.height, make_.down) + 1 - params_.height};
  }
  std::int64_t bytes() const override {
    return static_cast<std::int64_t>(tensors() * halves_ * sizeof(__half));
  }
  Dead aside() const override { return pixels(slopes_.size() + 1); }
  Dead spent() const override { return pixels(slopes_.size()); }
  cudaError_t run(cudaStream_t stream, const Dead& dead) const override {
    Params p = params_;
    for (std::size_t i = 0; i < slopes_.size(); ++i) {
      p.in = reinterpret_cast<const char*>(image(i));
      p.out = reinterpret_cast<char*>(image(i + 1));
      if (make_.precise) {
        // The layer before the chain says nothing of what it lost.
        p.in_lost = i == 0 ? nullptr : reinterpret_cast<const char*>(image(i, true));
        p.out_lost = reinterpret_cast<char*>(image(i + 1, true));
      }
      p.w = reinterpret_cast<const uint4*>(weights_.as<const std::uint32_t>() + i * weight_words_);
      p.bias = biases_.as<const float>() + i * bias_words_;
      p.slope = slopes_[i];
      const Dead over = i == 0 ? dead : Dead{};
      kernel_.of(over)<<<grid_, make_.threads, static_cast<std::size_t>(make_.shared), stream>>>(p, over);
    }
    return cudaGetLastError();
  }

 private:
  // The scale of the residual folded into the weights and the biases.
  conv_native::Dense together(const RifeNativeConv& layer, std::vector<float>& biases) const {
    conv_native::Dense dense = conv_native::dense_weights(layer, conv_native::Kind::kSame, make_.channels);
    biases.insert(biases.end(), dense.bias.begin(), dense.bias.end());
    return dense;
  }
  // The weights as they are; the biases scaled, then the scales.
  conv_native::Dense apart(const RifeNativeConv& layer, std::vector<float>& biases) const {
    RifeNativeConv plain = layer;
    plain.scale.clear();
    conv_native::Dense dense = conv_native::dense_weights(plain, conv_native::Kind::kSame, make_.channels);
    std::ranges::transform(dense.bias, layer.scale, std::back_inserter(biases), std::multiplies{});
    biases.insert(biases.end(), layer.scale.begin(), layer.scale.end());
    return dense;
  }

  // Two that take turns, then what they lost.
  std::size_t tensors() const { return make_.precise ? 4 : 2; }
  // The pixel (0, 0) of what the layer i reads, and the one before it writes; or of what it lost.
  __half* image(std::size_t i, bool lost = false) const {
    return tensors_[i % 2 + (lost ? 2 : 0)].as<__half>() + row_ + make_.channels;
  }
  // Those of image(i), and what they lost: the zeros around them stay.
  Dead pixels(std::size_t i) const {
    if (images_ > 1) return {};
    const auto run = [&](bool lost) {
      return lines_in(reinterpret_cast<const char*>(image(i, lost)),
                      std::int64_t{params_.width} * make_.channels * static_cast<int>(sizeof(__half)),
                      params_.height, params_.row);
    };
    return {{run(false), make_.precise ? run(true) : Dead::Run{}}};
  }

  Make make_;
  int images_;
  Both<void(Params, Dead)> kernel_;
  int row_;  // in halves, frame included
  std::size_t halves_;
  Params params_;
  dim3 grid_;
  std::vector<float> slopes_;                      // one per layer
  std::size_t weight_words_ = 0, bias_words_ = 0;  // of a layer
  DeviceBuffer weights_, biases_;
  std::array<DeviceBuffer, 4> tensors_;
};

}  // namespace

bool takes(const RifeNativeConv& layer) {
  if (make_for(layer.cin) == nullptr || layer.transposed || layer.stride != 1 || layer.cin != layer.cout ||
      layer.scale.empty() || layer.slope.empty())
    return false;
  const float slope = layer.slope.front();
  return slope <= 1.F && std::ranges::all_of(layer.slope, [&](float s) { return s == slope; });
}

std::unique_ptr<Chain> Chain::create(std::span<const RifeNativeConv> layers, int height, int width,
                                     int images, cudaStream_t stream, cudaError_t& error) {
  const auto alike = [&](const RifeNativeConv& l) { return l.cin == layers.front().cin && takes(l); };
  if (layers.empty() || height <= 0 || width <= 0 || images <= 0 || !std::ranges::all_of(layers, alike) ||
      (images > 1 && make_for(layers.front().cin)->several.without == nullptr)) {
    error = cudaErrorInvalidValue;
    return nullptr;
  }
  auto chain = std::make_unique<Loaded>(*make_for(layers.front().cin), height, width, images);
  error = chain->load(layers, stream);
  return error == cudaSuccess ? std::move(chain) : nullptr;
}

}  // namespace kirari::gpu::cuda::residual
