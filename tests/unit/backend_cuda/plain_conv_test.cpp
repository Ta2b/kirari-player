// The last convolutions of TemporalFix's blocks (kernels/conv/plain.h) on the card, without a model: each
// number of channels against the same layer in double (conv_reference.h), at sizes that are not whole strips,
// for one image and for several.
#include <array>
#include <cstddef>
#include <cuda_runtime_api.h>
#include <format>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "card_images.h"
#include "conv_reference.h"
#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/conv/plain.h"
#include "interpolation_rig.h"
#include "onnx/gmfss_grid.h"

namespace kirari::test {
namespace {

namespace cuda = gpu::cuda;

constexpr int kOutputs = 11;
// Some of the outputs, in an order of their own, between zeros.
constexpr std::array<int, 16> kOrder{4, 1, -1, 0, 10, -1, 2, 7, 3, 9, 8, -1, 5, 6, -1, 0};

// The largest NMSE, on random numbers.
constexpr double kTolerance = 4e-6;

std::span<const int> order_of(int channels) {
  return std::span(kOrder).first(channels == 48 ? 8 : 16);
}

Values ordered(const Values& outputs, std::span<const int> order) {
  Values to(outputs.height, outputs.width, static_cast<int>(order.size()));
  for (int y = 0; y < to.height; ++y)
    for (int x = 0; x < to.width; ++x)
      for (int c = 0; c < to.channels; ++c)
        if (const int output = order[static_cast<std::size_t>(c)]; output >= 0)
          to.at(y, x, c) = outputs.at(y, x, output);
  return to;
}

struct Size {
  int height = 0, width = 0, images = 1;
  cuda::Gaps gaps;  // of the input
};
void check_layer(int channels, const Size& size, unsigned seed) {
  INFO(std::format("{} channels, {} of {}x{}", channels, size.images, size.width, size.height));
  Draw draw(seed);
  const onnx::GmfssGridConv conv = draw.conv(channels, kOutputs);
  const std::span<const int> order = order_of(channels);
  cudaError_t error = cudaSuccess;
  const auto plain =
      cuda::Plain::create(native(conv), order, size.height, size.width, size.images, nullptr, error);
  INFO(cudaGetErrorString(error));
  REQUIRE(plain != nullptr);

  std::vector<Values> images, expected;
  for (int i = 0; i < size.images; ++i) {
    images.push_back(draw.values(size.height, size.width, channels, 1.F));
    expected.push_back(ordered(convolved(conv, images.back(), nullptr), order));
  }
  const CardImages source({.images = size.images,
                           .height = size.height,
                           .width = size.width,
                           .channels = channels,
                           .gaps = size.gaps,
                           .around = cuda::kReadAround},
                          images);
  const CardImages target({.images = size.images,
                           .height = size.height,
                           .width = size.width,
                           .channels = static_cast<int>(order.size()),
                           .gaps = {},
                           .around = 256});
  REQUIRE(plain->run(nullptr, source.first(), size.gaps, target.first(), {}) == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  target.check(std::format("conv.plain.{}", channels), expected, kTolerance);
}

}  // namespace

TEST_CASE("Last convolutions of a block: every number of channels against the layer in double",
          "[backend_cuda][cuda][plain][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  unsigned seed = 1;
  for (const int channels : {48, 64, 96}) {
    // Strips and a part of one, less than a strip, whole strips, fewer rows than warps, a single point.
    check_layer(channels, {.height = 21, .width = 37}, seed++);
    check_layer(channels, {.height = 23, .width = 7, .images = 2, .gaps = {.pixels = 1, .rows = 1}}, seed++);
    check_layer(channels, {.height = 6, .width = 32, .images = 3, .gaps = {.pixels = 2}}, seed++);
    check_layer(channels, {.height = 1, .width = 97}, seed++);
    check_layer(channels, {.height = 1, .width = 1, .images = 6}, seed++);
    // A block of TemporalFix at 1080p.
    check_layer(channels, {.height = 68, .width = 120, .images = 6}, seed++);
  }
}

TEST_CASE("Last convolutions of a block: the kernels refuse what they do not do", "[backend_cuda][plain]") {
  Draw draw(9);
  const cuda::RifeNativeConv layer = native(draw.conv(48, kOutputs));
  const auto refused = [&](const cuda::RifeNativeConv& of, std::span<const int> order) {
    cudaError_t error = cudaSuccess;
    return cuda::Plain::create(of, order, 8, 8, 1, nullptr, error) == nullptr &&
           error == cudaErrorInvalidValue;
  };
  CHECK(refused(native(draw.conv(32, kOutputs)), order_of(48)));
  CHECK(refused(layer, order_of(64)));
  CHECK(refused(layer, std::array{0, 1, 2, 3, 4, 5, 6, kOutputs}));
  const auto changed = [&](const auto& change) {
    cuda::RifeNativeConv other = layer;
    change(other);
    return other;
  };
  CHECK(refused(changed([](auto& l) { l.stride = 2; }), order_of(48)));
  CHECK(refused(changed([](auto& l) { l.transposed = true; }), order_of(48)));
  CHECK(refused(changed([](auto& l) { l.slope.assign(kOutputs, .2F); }), order_of(48)));
  CHECK(refused(changed([](auto& l) { l.scale.assign(kOutputs, 1.F); }), order_of(48)));
}

}  // namespace kirari::test
