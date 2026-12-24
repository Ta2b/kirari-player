// The chains of residual layers of RIFE, DistilDRBA, TemporalFix and GMFSS's IFNet (kernels/conv/residual.h)
// on the card, without a model: each shape against the same layers in double (conv_reference.h), at sizes
// that are not whole cells nor whole units, for one image and for several, and the frame of zeros around
// their tensors, which no run may write.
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
#include "interpolation_rig.h"
#include "node_parity.h"

namespace kirari::test {
namespace {

namespace cuda = gpu::cuda;

// For a layer, of random numbers, the worst case: Winograd in f16, then the direct products, where the
// rounding of the output counts the most.
constexpr double tolerance(int channels) {
  return channels < 128 ? 2e-6 : 2e-7;
}
struct Size {
  int height = 0, width = 0, images = 1;
};

Values replayed(const std::vector<cuda::RifeNativeConv>& layers, Values values) {
  for (const cuda::RifeNativeConv& layer : layers) values = replayed(layer, values);
  return values;
}

class ChainOnCard {
 public:
  ChainOnCard(const std::vector<cuda::RifeNativeConv>& layers, Size size)
      : size_(size), channels_(layers.front().cin) {
    REQUIRE(cudaStreamCreate(&stream_) == cudaSuccess);
    cudaError_t error = cudaSuccess;
    chain_ = cuda::residual::Chain::create(layers, size.height, size.width, size.images, stream_, error);
    INFO(cudaGetErrorString(error));
    REQUIRE(chain_ != nullptr);
  }
  ~ChainOnCard() { static_cast<void>(cudaStreamDestroy(stream_)); }
  ChainOnCard(const ChainOnCard&) = delete;
  ChainOnCard& operator=(const ChainOnCard&) = delete;

  // What the layers around the chain do: they write and read the pixels of the images, and nothing else.
  std::vector<Values> run(const std::vector<Values>& images) const {
    const std::size_t row = static_cast<std::size_t>(size_.width * channels_) * sizeof(std::uint16_t),
                      pitch = row + static_cast<std::size_t>(chain_->gaps().pixels * channels_) *
                                        sizeof(std::uint16_t);
    const auto rows = static_cast<std::size_t>(size_.height);
    // Where an image begins, in bytes from the first one.
    const auto place = [&](std::size_t image) {
      return image * (rows + static_cast<std::size_t>(chain_->gaps().rows)) * pitch;
    };
    for (std::size_t i = 0; i < images.size(); ++i) {
      const std::vector<std::uint16_t> halves = packed(images[i], Layout::kPixels, channels_);
      REQUIRE(cudaMemcpy2D(reinterpret_cast<std::byte*>(chain_->input()) + place(i), pitch, halves.data(),
                           row, row, rows, cudaMemcpyHostToDevice) == cudaSuccess);
    }
    REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
    REQUIRE(chain_->run(stream_, {}) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream_) == cudaSuccess);
    std::vector<Values> out;
    for (std::size_t i = 0; i < images.size(); ++i) {
      std::vector<std::uint16_t> halves(rows * row / sizeof(std::uint16_t));
      REQUIRE(cudaMemcpy2D(halves.data(), row,
                           reinterpret_cast<const std::byte*>(chain_->output()) + place(i), pitch, row, rows,
                           cudaMemcpyDeviceToHost) == cudaSuccess);
      out.push_back(unpacked(halves, Layout::kPixels, size_.height, size_.width, channels_));
    }
    return out;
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
  const auto check = [&](int channels, const Size& size) {
    INFO(std::format("{} channels, {} of {}x{}", channels, size.images, size.width, size.height));
    Draw draw(seed++);
    const std::vector<cuda::RifeNativeConv> layers{residual_layer(draw, channels)};
    std::vector<Values> in;
    for (int i = 0; i < size.images; ++i) in.push_back(draw.values(size.height, size.width, channels, 1.F));
    const std::vector<Values> out = ChainOnCard(layers, size).run(in);
    for (std::size_t i = 0; i < in.size(); ++i)
      check_node(std::format("conv.residual.{}.{}x{}.{}", channels, size.width, size.height, i), out[i].v,
                 replayed(layers, in[i]).v, tolerance(channels));
  };
  // Strips and a part of one; the coarse blocks of RIFE at 1080p; less than a strip, several rows of cells to
  // a unit; whole strips, of either kernel; a single cell.
  for (const Size& size : {Size{21, 37}, Size{34, 60}, Size{23, 8}, Size{8, 30}, Size{6, 32}, Size{1, 1}})
    for (const int channels : {32, 64, 96, 128, 192}) check(channels, size);
  // The first block of TemporalFix at 1080p, then images that end inside a cell.
  for (const Size& size : {Size{34, 60, 6}, Size{17, 30, 6}, Size{7, 33, 2}, Size{1, 1, 6}}) check(96, size);
}

TEST_CASE("Residual layers: a chain replays its layers, and its frame stays at zero",
          "[backend_cuda][cuda][residual][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  unsigned seed = 50;
  for (const int channels : {32, 64, 96, 128, 192}) {
    CAPTURE(channels);
    Draw draw(seed++);
    const Size size{21, 37, channels == 96 ? 3 : 1};
    std::vector<cuda::RifeNativeConv> layers;
    for (int i = 0; i < 3; ++i) layers.push_back(residual_layer(draw, channels));
    const ChainOnCard chain(layers, size);
    std::vector<Values> first, second;
    for (int i = 0; i < size.images; ++i) {
      first.push_back(draw.values(size.height, size.width, channels, 1.F));
      second.push_back(draw.values(size.height, size.width, channels, 4.F));
    }
    const std::vector<Values> out = chain.run(first);
    static_cast<void>(chain.run(second));
    const std::vector<Values> again = chain.run(first);
    for (std::size_t i = 0; i < out.size(); ++i) {
      CHECK((again[i].v == out[i].v));
      check_node(std::format("conv.residual.chain.{}.{}", channels, i), out[i].v,
                 replayed(layers, first[i]).v, 3. * tolerance(channels));
    }
  }
}

TEST_CASE("Residual layers: the chains refuse what their kernels do not do", "[backend_cuda][residual]") {
  Draw draw(9);
  const cuda::RifeNativeConv layer = residual_layer(draw, 32);
  CHECK(cuda::residual::takes(layer));
  const auto refused = [&](const auto& change) {
    cuda::RifeNativeConv other = layer;
    change(other);
    return !cuda::residual::takes(other);
  };
  CHECK(refused([](auto& l) { l.stride = 2; }));
  CHECK(refused([](auto& l) { l.transposed = true; }));
  CHECK(refused([](auto& l) { l.cout = 64; }));
  CHECK(refused([](auto& l) { l.cin = l.cout = 48; }));
  CHECK(refused([](auto& l) { l.scale.clear(); }));
  CHECK(refused([](auto& l) { l.slope.clear(); }));
  CHECK(refused([](auto& l) { l.slope.back() = .3F; }));
  CHECK(refused([](auto& l) { l.slope.assign(l.slope.size(), 1.5F); }));
  // Several images to a launch: those of TemporalFix only.
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  for (const int channels : {32, 64, 128, 192}) {
    cudaError_t error = cudaSuccess;
    const std::vector<cuda::RifeNativeConv> layers{residual_layer(draw, channels)};
    CHECK(cuda::residual::Chain::create(layers, 8, 8, 2, nullptr, error) == nullptr);
    CHECK(error == cudaErrorInvalidValue);
  }
}

}  // namespace kirari::test
