// The separable residual layers of TemporalFix (kernels/conv/separable.h) on the card, without a model: each
// number of channels against the same layer in double (conv_reference.h), at sizes that are not whole strips,
// for one image and for several.
#include <algorithm>
#include <cuda_runtime_api.h>
#include <format>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "card_images.h"
#include "conv_reference.h"
#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/conv/separable.h"
#include "interpolation_rig.h"

namespace kirari::test {
namespace {

namespace cuda = gpu::cuda;

// The largest NMSE, on random numbers.
constexpr double kTolerance = 1e-6;

struct Size {
  int height = 0, width = 0, images = 1;
};
void check_layer(int channels, const Size& size, unsigned seed) {
  INFO(std::format("{} channels, {} of {}x{}", channels, size.images, size.width, size.height));
  Draw draw(seed);
  const cuda::RifeNativeConv layer = residual_layer(draw, channels, Residual::kSeparable);
  cudaError_t error = cudaSuccess;
  const auto separable = cuda::Separable::create(layer, size.height, size.width, size.images, nullptr, error);
  INFO(cudaGetErrorString(error));
  REQUIRE(separable != nullptr);

  std::vector<Values> images, expected;
  for (int i = 0; i < size.images; ++i) {
    images.push_back(draw.values(size.height, size.width, channels, 1.F));
    expected.push_back(replayed(layer, images.back()));
  }
  const CardImages::Shape shape{.images = size.images,
                                .height = size.height,
                                .width = size.width,
                                .channels = channels,
                                .gaps = {},
                                .around = cuda::kReadAround};
  const CardImages source(shape, images), target(shape);
  REQUIRE(separable->run(nullptr, source.first(), target.first(), {}) == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  target.check(std::format("conv.separable.{}", channels), expected, kTolerance);
}

}  // namespace

TEST_CASE("Separable layers: every number of channels against the layer in double",
          "[backend_cuda][cuda][separable][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  unsigned seed = 1;
  for (const int channels : {48, 64}) {
    // Strips and a part of one, less than a strip, whole strips, fewer rows than warps, a single point.
    check_layer(channels, {.height = 21, .width = 37}, seed++);
    check_layer(channels, {.height = 23, .width = 8, .images = 2}, seed++);
    check_layer(channels, {.height = 6, .width = 32, .images = 3}, seed++);
    check_layer(channels, {.height = 1, .width = 97}, seed++);
    check_layer(channels, {.height = 1, .width = 1, .images = 6}, seed++);
    // A block of TemporalFix at 1080p.
    check_layer(channels, {.height = 68, .width = 120, .images = 6}, seed++);
  }
}

TEST_CASE("Separable layers: the kernels refuse what they do not do", "[backend_cuda][separable]") {
  Draw draw(9);
  const cuda::RifeNativeConv layer = residual_layer(draw, 48, Residual::kSeparable);
  CHECK(cuda::Separable::takes(layer));
  CHECK_FALSE(cuda::Separable::takes(residual_layer(draw, 32, Residual::kSeparable)));
  cuda::RifeNativeConv other = layer;
  other.depth.clear();
  CHECK_FALSE(cuda::Separable::takes(other));
  other = layer;
  other.scale.clear();
  CHECK_FALSE(cuda::Separable::takes(other));
  other = layer;
  other.slope.back() = .1F;
  CHECK_FALSE(cuda::Separable::takes(other));
  std::ranges::fill(other.slope, 1.5F);
  CHECK_FALSE(cuda::Separable::takes(other));
  cudaError_t error = cudaSuccess;
  CHECK(cuda::Separable::create(other, 8, 8, 1, nullptr, error) == nullptr);
  CHECK(error == cudaErrorInvalidValue);
}

}  // namespace kirari::test
