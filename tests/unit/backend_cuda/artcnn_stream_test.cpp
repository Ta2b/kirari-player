// ArtCNN's network in one launch (nets/artcnn/net.h) on the card, without a model: networks of random weights
// against their seven layers in double (conv_reference.h), at sizes that are whole neither in strips nor in
// stages of the kernel, down to one pixel. Around the images, no number: what the kernel reads or writes
// there shows.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "card_images.h"
#include "conv_reference.h"
#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/nets/artcnn/net.h"
#include "interpolation_rig.h"
#include "kernels/ref/half.h"

namespace kirari::test {
namespace {

namespace cuda = gpu::cuda;

// The largest NMSE, on random numbers.
constexpr double kTolerance = 2e-5;

struct Size {
  int height = 0, width = 0;
};

// Seven layers like those of ArtCNN: the first is linear, four have an activation, the sixth receives the
// output of the first, the last gives the four phases, most of them between the bounds of the image.
cuda::ArtcnnLayers random_layers(Draw& draw, int channels) {
  cuda::ArtcnnLayers layers{.conv = {}, .luma = {.2126F, .7152F, .0722F}};
  for (std::size_t i = 0; i < layers.conv.size(); ++i) {
    const bool last = i + 1 == layers.conv.size(), active = i > 0 && i < 5;
    layers.conv[i] =
        native(draw.conv(i == 0 ? 1 : channels, last ? 4 : channels, 1, false, 1.F, active ? 0.F : 1.F));
    if (!last) continue;
    for (float& v : layers.conv[i].weights) v *= .125F;
    for (float& v : layers.conv[i].bias) v = .5F + .25F * v;
  }
  return layers;
}

// The three planes of the enlarged image.
std::vector<Values> enlarged(const cuda::ArtcnnLayers& layers, const std::vector<Values>& rgb) {
  const int height = rgb[0].height, width = rgb[0].width;
  Values luma(height, width, 1);
  for (std::size_t i = 0; i < luma.v.size(); ++i)
    for (std::size_t c = 0; c < 3; ++c) luma.v[i] += static_cast<double>(layers.luma[c]) * rgb[c].v[i];
  const Values first = replayed(layers.conv[0], luma);
  Values x = first;
  for (std::size_t i = 1; i < 6; ++i) x = replayed(layers.conv[i], x);
  for (std::size_t i = 0; i < x.v.size(); ++i) x.v[i] += first.v[i];
  const Values phases = replayed(layers.conv[6], x);

  // The pixel of the image under one of the enlarged one, and the nearest of the others on its side.
  const auto other = [](int at, int size) {
    return std::clamp(at / 2 + (at % 2 == 0 ? -1 : 1), 0, size - 1);
  };
  std::vector<Values> out(3, Values(2 * height, 2 * width, 1));
  for (std::size_t c = 0; c < 3; ++c)
    for (int y = 0; y < 2 * height; ++y)
      for (int x2 = 0; x2 < 2 * width; ++x2) {
        const auto colour = [&](int row, int column) {
          return rgb[c].at(row, column, 0) - luma.at(row, column, 0);
        };
        const auto across = [&](int row) {
          return .75 * colour(row, x2 / 2) + .25 * colour(row, other(x2, width));
        };
        const double light = std::clamp(phases.at(y / 2, x2 / 2, 2 * (y % 2) + x2 % 2),
                                        static_cast<double>(layers.low), static_cast<double>(layers.high));
        out[c].at(y, x2, 0) =
            std::clamp(light + .75 * across(y / 2) + .25 * across(other(y, height)), 0., 1.);
      }
  return out;
}

void check_network(int channels, const Size& size, unsigned seed) {
  INFO(std::format("{} channels, {}x{}", channels, size.width, size.height));
  Draw draw(seed);
  const cuda::ArtcnnLayers layers = random_layers(draw, channels);
  std::vector<Values> rgb;
  for (int c = 0; c < 3; ++c) {
    rgb.push_back(draw.values(size.height, size.width, 1, .5F));
    for (double& v : rgb.back().v) v = as_half(v + .5);
  }
  std::string why;
  cudaError_t failure = cudaSuccess;
  const auto net = cuda::ArtcnnNet::create(layers, size.height, size.width, why, failure);
  INFO(why);
  REQUIRE(net != nullptr);
  const CardImages source(
      {.images = 3, .height = size.height, .width = size.width, .channels = 1, .gaps = {}, .around = 4096},
      rgb);
  const CardImages target({.images = 3,
                           .height = 2 * size.height,
                           .width = 2 * size.width,
                           .channels = 1,
                           .gaps = {},
                           .around = 4096});
  REQUIRE(net->launch(nullptr, source.first(), target.first()) == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  target.check(std::format("artcnn.net.{}", channels), enlarged(layers, rgb), kTolerance);
}

// The enlarged image of the first columns of a picture, in halves.
std::vector<std::uint16_t> enlarged_on_card(const cuda::ArtcnnLayers& layers,
                                            const std::vector<std::uint16_t>& picture, const Size& whole,
                                            int width) {
  const auto rows = static_cast<std::size_t>(3 * whole.height), columns = static_cast<std::size_t>(width);
  std::vector<std::uint16_t> in(rows * columns), out(4 * in.size());
  for (std::size_t y = 0; y < rows; ++y)
    std::copy_n(picture.data() + y * static_cast<std::size_t>(whole.width), columns, in.data() + y * columns);
  std::string why;
  cudaError_t failure = cudaSuccess;
  const auto net = cuda::ArtcnnNet::create(layers, whole.height, width, why, failure);
  INFO(why);
  REQUIRE(net != nullptr);
  cuda::DeviceBuffer source, target;
  REQUIRE(source.upload(in.data(), in.size() * sizeof(in[0])) == cudaSuccess);
  REQUIRE(target.allocate(out.size() * sizeof(out[0])) == cudaSuccess);
  REQUIRE(net->launch(nullptr, source.as<void>(), target.as<void>()) == cudaSuccess);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  REQUIRE(cudaMemcpy(out.data(), target.as<void>(), out.size() * sizeof(out[0]), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
  return out;
}

}  // namespace

TEST_CASE("ArtCNN in one launch: networks of 16 and 32 channels against their layers in double",
          "[backend_cuda][cuda][artcnn][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  unsigned seed = 1;
  for (const int channels : {16, 32}) {
    // A pixel, a row, a column: every border at once. Blocks take several strips in the longest row.
    for (const Size& size :
         {Size{1, 1}, Size{1, 2}, Size{2, 1}, Size{2, 2}, Size{3, 3}, Size{1, 4001}, Size{700, 1}})
      check_network(channels, size, seed++);
    // The useful columns of one strip and of two, one more, one less; heights of every remainder of a stage.
    for (const Size& size : {Size{5, 59}, Size{7, 58}, Size{6, 60}, Size{4, 113}, Size{8, 112}, Size{9, 114},
                             Size{19, 122}, Size{23, 123}, Size{20, 124}, Size{12, 241}})
      check_network(channels, size, seed++);
    for (const Size& size : {Size{33, 57}, Size{101, 61}, Size{90, 160}, Size{64, 171}})
      check_network(channels, size, seed++);
  }
}

// The blocks go through long pieces of strips here, and from the end of one to the top of the next one.
// Without its right side, a picture has pieces cut elsewhere, of other strips too with 32 channels: what a
// warp would read before another one has written it is not the same any more.
TEST_CASE("ArtCNN in one launch: the way the blocks share a picture does not show in its pixels",
          "[backend_cuda][cuda][artcnn][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  constexpr Size kWhole{1080, 1920};
  constexpr int kReach = 8;  // columns that see the right side
  for (const int channels : {16, 32}) {
    Draw draw(static_cast<unsigned>(channels));
    const cuda::ArtcnnLayers layers = random_layers(draw, channels);
    std::vector<std::uint16_t> picture;
    for (const float v : draw.numbers(std::size_t{3} * kWhole.height * kWhole.width, .5F))
      picture.push_back(kernels::ref::float_to_half(v + .5F));
    const auto whole = enlarged_on_card(layers, picture, kWhole, kWhole.width);
    for (const int width : {1303, 640}) {
      const auto part = enlarged_on_card(layers, picture, kWhole, width);
      std::size_t others = 0;
      for (std::size_t y = 0; y < std::size_t{6} * kWhole.height; ++y)
        for (std::size_t x = 0; x < static_cast<std::size_t>(2 * (width - kReach)); ++x)
          if (part[y * static_cast<std::size_t>(2 * width) + x] !=
              whole[y * static_cast<std::size_t>(2 * kWhole.width) + x])
            ++others;
      INFO(std::format("{} channels, the first {} columns", channels, width));
      CHECK(others == 0);
    }
  }
}

TEST_CASE("ArtCNN in one launch: a network that the kernel does not do is refused",
          "[backend_cuda][artcnn]") {
  const auto refused = [](const auto& change) {
    Draw draw(9);
    cuda::ArtcnnLayers layers = random_layers(draw, 16);
    change(layers);
    std::string why;
    cudaError_t failure = cudaErrorUnknown;
    const auto net = cuda::ArtcnnNet::create(layers, 8, 8, why, failure);
    return net == nullptr && failure == cudaSuccess && !why.empty();
  };
  CHECK(refused([](cuda::ArtcnnLayers& of) {
    Draw draw(9);
    of = random_layers(draw, 24);
  }));
  CHECK(refused([](cuda::ArtcnnLayers& of) { of.conv[3].cin = 32; }));
  CHECK(refused([](cuda::ArtcnnLayers& of) { of.conv[0].cin = 3; }));
  CHECK(refused([](cuda::ArtcnnLayers& of) { of.luma[1] = 0.F; }));
}

}  // namespace kirari::test
