// The chains of residual layers of RIFE, DistilDRBA and GMFSS's IFNet (kernels/conv/residual.h) on the card,
// without a model: each shape against the same layers in double (conv_reference.h), at sizes that are not
// whole cells nor whole units, and the frame of zeros around their tensors, which no run may write.
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <format>
#include <memory>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "conv_reference.h"
#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/conv/residual.h"
#include "node_parity.h"
#include "onnx/gmfss_grid.h"

namespace kirari::test {
namespace {

namespace cuda = gpu::cuda;

// For a layer, of random numbers, the worst case: Winograd in f16, then the direct products, where the
// rounding of the output counts the most.
constexpr double tolerance(int channels) {
  return channels < 128 ? 2e-6 : 2e-7;
}
constexpr float kSlope = .2F;

struct Size {
  int height, width;
};

// A layer as the networks have it, its residual scaled per channel.
cuda::RifeNativeConv drawn_layer(Draw& draw, int channels) {
  const onnx::GmfssGridConv conv = draw.conv(channels, channels);
  const auto count = static_cast<std::size_t>(channels);
  return {.cin = channels,
          .cout = channels,
          .weights = conv.weights,
          .bias = conv.bias,
          .slope = std::vector<float>(count, kSlope),
          .scale = draw.numbers(count, 1.F)};
}

Values replayed(const std::vector<cuda::RifeNativeConv>& layers, Values values) {
  for (const cuda::RifeNativeConv& layer : layers) {
    onnx::GmfssGridConv conv{.cin = layer.cin,
                             .cout = layer.cout,
                             .weights = layer.weights,
                             .bias = layer.bias,
                             .out_slope = kSlope};
    const std::size_t taps = conv.weights.size() / layer.scale.size();
    for (std::size_t i = 0; i < conv.weights.size(); ++i) conv.weights[i] *= layer.scale[i / taps];
    for (std::size_t i = 0; i < conv.bias.size(); ++i) conv.bias[i] *= layer.scale[i];
    values = convolved(conv, values, &values);
  }
  return values;
}

class ChainOnCard {
 public:
  ChainOnCard(const std::vector<cuda::RifeNativeConv>& layers, Size size)
      : size_(size), channels_(layers.front().cin) {
    REQUIRE(cudaStreamCreate(&stream_) == cudaSuccess);
    cudaError_t error = cudaSuccess;
    chain_ = cuda::residual::Chain::create(layers, size.height, size.width, stream_, error);
    INFO(cudaGetErrorString(error));
    REQUIRE(chain_ != nullptr);
  }
  ~ChainOnCard() { static_cast<void>(cudaStreamDestroy(stream_)); }
  ChainOnCard(const ChainOnCard&) = delete;
  ChainOnCard& operator=(const ChainOnCard&) = delete;

  // What the layers around the chain do: they write and read the pixels of the image, and nothing else.
  std::vector<std::uint16_t> run(const Values& in) const {
    std::vector<std::uint16_t> halves = packed(in, Layout::kPixels, channels_);
    const std::size_t row = halves.size() / static_cast<std::size_t>(size_.height) * 2;
    const std::size_t gap = static_cast<std::size_t>(chain_->gap() * channels_) * 2;
    const auto rows = static_cast<std::size_t>(size_.height);
    REQUIRE(cudaMemcpy2DAsync(chain_->input(), row + gap, halves.data(), row, row, rows,
                              cudaMemcpyHostToDevice, stream_) == cudaSuccess);
    REQUIRE(chain_->run(stream_) == cudaSuccess);
    REQUIRE(cudaMemcpy2DAsync(halves.data(), row, chain_->output(), row + gap, row, rows,
                              cudaMemcpyDeviceToHost, stream_) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream_) == cudaSuccess);
    return halves;
  }

 private:
  Size size_;
  int channels_;
  cudaStream_t stream_ = nullptr;
  std::unique_ptr<cuda::residual::Chain> chain_;
};

}  // namespace

TEST_CASE("Residual layers: every shape against the layers in double",
          "[backend_cuda][cuda][residual][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  unsigned seed = 1;
  // Strips and a part of one; the coarse blocks of RIFE at 1080p; less than a strip, several rows of cells to
  // a unit; whole strips, of either kernel; a single cell.
  for (const Size size : {Size{21, 37}, Size{34, 60}, Size{23, 8}, Size{8, 30}, Size{6, 32}, Size{1, 1}})
    for (const int channels : {32, 64, 96, 128, 192}) {
      Draw draw(seed++);
      const std::vector<cuda::RifeNativeConv> layers{drawn_layer(draw, channels)};
      const Values in = draw.values(size.height, size.width, channels, 1.F);
      const std::vector<std::uint16_t> out = ChainOnCard(layers, size).run(in);
      check_node(std::format("conv.residual.{}.{}x{}", channels, size.width, size.height),
                 unpacked(out, Layout::kPixels, size.height, size.width, channels).v, replayed(layers, in).v,
                 tolerance(channels));
    }
}

TEST_CASE("Residual layers: a chain replays its layers, and its frame stays at zero",
          "[backend_cuda][cuda][residual][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  constexpr Size kSize{21, 37};
  unsigned seed = 50;
  for (const int channels : {32, 64, 96, 128, 192}) {
    CAPTURE(channels);
    Draw draw(seed++);
    std::vector<cuda::RifeNativeConv> layers;
    for (int i = 0; i < 3; ++i) layers.push_back(drawn_layer(draw, channels));
    const ChainOnCard chain(layers, kSize);
    const Values first = draw.values(kSize.height, kSize.width, channels, 1.F);
    const Values second = draw.values(kSize.height, kSize.width, channels, 4.F);
    const std::vector<std::uint16_t> out = chain.run(first);
    static_cast<void>(chain.run(second));
    CHECK(chain.run(first) == out);
    check_node(std::format("conv.residual.chain.{}", channels),
               unpacked(out, Layout::kPixels, kSize.height, kSize.width, channels).v,
               replayed(layers, first).v, 3. * tolerance(channels));
  }
}

TEST_CASE("Residual layers: the chains refuse what their kernels do not do", "[backend_cuda][residual]") {
  Draw draw(9);
  const cuda::RifeNativeConv layer = drawn_layer(draw, 32);
  CHECK(cuda::residual::takes(layer, true));
  // Without the f16 sums, the first blocks only.
  CHECK(!cuda::residual::takes(layer, false));
  CHECK(cuda::residual::takes(drawn_layer(draw, 128), false));
  const auto refused = [&](const auto& change) {
    cuda::RifeNativeConv other = layer;
    change(other);
    return !cuda::residual::takes(other, true);
  };
  CHECK(refused([](auto& l) { l.stride = 2; }));
  CHECK(refused([](auto& l) { l.transposed = true; }));
  CHECK(refused([](auto& l) { l.cout = 64; }));
  CHECK(refused([](auto& l) { l.cin = l.cout = 48; }));
  CHECK(refused([](auto& l) { l.scale.clear(); }));
  CHECK(refused([](auto& l) { l.slope.clear(); }));
  CHECK(refused([](auto& l) { l.slope.back() = .3F; }));
  CHECK(refused([](auto& l) { l.slope.assign(l.slope.size(), 1.5F); }));
}

}  // namespace kirari::test
