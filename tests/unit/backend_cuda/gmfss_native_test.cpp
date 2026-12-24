// GMFSS's native networks on the card (nets/gmfss/net.h), without a model: networks of the same layers as the
// GridNet, the FeatureNet and the MetricNet, at random weights, against the same convolutions in double
// (conv_reference.h). The edges of the image, whose weights are apart in the last layers of the GridNet, are
// also judged alone.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "conv_reference.h"
#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/nets/gmfss/net.h"
#include "node_parity.h"
#include "onnx/gmfss_grid.h"
#include "onnx/gmfss_pair_grid.h"

namespace kirari::test {
namespace {

using gpu::cuda::DeviceBuffer;
using onnx::GmfssGrid;

constexpr int kHeight = 64, kWidth = 96;  // of the fusion: the images are twice that

// Random numbers through ten layers, the worst case for the sums in f16.
constexpr double kNmse = 2e-4;

// A tensor of the card, by planes or by groups of eight channels.
class OnCard {
 public:
  explicit OnCard(const Values& values, Layout layout = Layout::kPlanes) {
    const std::vector<std::uint16_t> halves = packed(values, layout, values.channels);
    REQUIRE(memory_.upload(halves.data(), halves.size() * 2) == cudaSuccess);
  }
  OnCard(int height, int width, int channels, Layout layout = Layout::kPlanes)
      : layout_(layout), height_(height), width_(width), channels_(channels) {
    REQUIRE(memory_.allocate(bytes()) == cudaSuccess);
  }
  void* data() const { return memory_.as<void>(); }
  Values read() const {
    std::vector<std::uint16_t> halves(bytes() / 2);
    REQUIRE(cudaMemcpy(halves.data(), data(), bytes(), cudaMemcpyDeviceToHost) == cudaSuccess);
    return unpacked(halves, layout_, height_, width_, channels_);
  }

 private:
  std::size_t bytes() const {
    return static_cast<std::size_t>(height_) * static_cast<std::size_t>(width_) *
           static_cast<std::size_t>(channels_) * 2;
  }
  DeviceBuffer memory_;
  Layout layout_ = Layout::kPlanes;
  int height_ = 0, width_ = 0, channels_ = 0;
};

// Channels [first, first + count) of a tensor, and two tensors one after the other.
Values slice(const Values& t, int first, int count) {
  Values out(t.height, t.width, count);
  for (int y = 0; y < t.height; ++y)
    for (int x = 0; x < t.width; ++x)
      for (int c = 0; c < count; ++c) out.at(y, x, c) = t.at(y, x, first + c);
  return out;
}
Values joined(const Values& a, const Values& b) {
  Values out(a.height, a.width, a.channels + b.channels);
  for (int y = 0; y < a.height; ++y)
    for (int x = 0; x < a.width; ++x) {
      for (int c = 0; c < a.channels; ++c) out.at(y, x, c) = a.at(y, x, c);
      for (int c = 0; c < b.channels; ++c) out.at(y, x, a.channels + c) = b.at(y, x, c);
    }
  return out;
}
// The values less than two pixels from an edge.
std::vector<double> edges(const Values& t) {
  std::vector<double> out;
  for (int y = 0; y < t.height; ++y)
    for (int x = 0; x < t.width; ++x)
      if (std::min({y, x, t.height - 1 - y, t.width - 1 - x}) < 2)
        for (int c = 0; c < t.channels; ++c) out.push_back(t.at(y, x, c));
  return out;
}

// Builds a network: each convolution writes a new tensor.
class Builder {
 public:
  explicit Builder(unsigned seed) : draw_(seed) {}
  Draw& draw() { return draw_; }
  int tensor(int level, int channels) {
    grid_.tensors.push_back({.level = level, .channels = channels});
    return static_cast<int>(grid_.tensors.size()) - 1;
  }
  void write(onnx::GmfssGridConv conv, int from, int skip, int to, bool shuffle = false) {
    grid_.steps.push_back(
        {.conv = std::move(conv), .from = from, .skip = skip, .to = to, .shuffle = shuffle});
  }
  int then(onnx::GmfssGridConv conv, int from, int skip = -1) {
    const int level = level_of(from) + (conv.transposed ? -1 : conv.stride - 1);
    const int to = tensor(level, (conv.cout + 15) / 16 * 16);
    write(std::move(conv), from, skip, to);
    return to;
  }
  const GmfssGrid& grid() const { return grid_; }

 private:
  int level_of(int id) const { return grid_.tensors[static_cast<std::size_t>(id)].level; }
  Draw draw_;
  GmfssGrid grid_;
};

// The layers of the GridNet: the heads of the three scales, a residual block at each, the ways down and up,
// the end.
GmfssGrid grid_net() {
  Builder net(11);
  Draw& draw = net.draw();
  const int x0 = net.tensor(0, 16), x1 = net.tensor(0, 128), x2 = net.tensor(1, 256), x3 = net.tensor(2, 384);
  const int features = net.then(draw.conv(64, 64), net.then(draw.conv(128, 64, 1, false, .41F, .18F), x1));
  const int full =
      net.then(draw.conv(64, 64), net.then(draw.conv(9, 64, 1, false, .25F, .28F), x0), features);
  const int full2 = net.then(draw.conv(64, 64), net.then(draw.conv(64, 64, 1, false, .2F, .07F), full), full);
  const int half = net.then(draw.conv(128, 128), net.then(draw.conv(256, 128, 1, false, .15F, .06F), x2));
  const int half2 =
      net.then(draw.conv(128, 128), net.then(draw.conv(64, 128, 2, false, .23F, .01F), full), half);
  const int low = net.then(draw.conv(192, 192), net.then(draw.conv(384, 192, 1, false, .07F, .03F), x3));
  const int low2 =
      net.then(draw.conv(192, 192), net.then(draw.conv(128, 192, 2, false, .04F, .005F), half2), low);
  const int up = net.then(draw.conv(128, 128, 1, false, .01F),
                          net.then(draw.conv(192, 128, 2, true, .05F), low2), half2);
  const int up2 =
      net.then(draw.conv(64, 64, 1, false, .02F), net.then(draw.conv(128, 64, 2, true, .05F), up), full2);
  const int last = net.then(draw.conv(64, 64, 1, false, 1.F, .04F), up2);
  const int wide = net.tensor(onnx::kGmfssFullLevel, 64), image = net.tensor(onnx::kGmfssFullLevel, 8);
  net.write(draw.conv(64, 256), last, -1, wide, true);
  // An image: around a half, seldom out of [0, 1].
  onnx::GmfssGridConv colours = draw.conv(64, 3);
  for (float& w : colours.weights) w *= .125F;
  for (float& b : colours.bias) b = .5F;
  net.write(std::move(colours), wide, -1, image);
  return net.grid();
}

GmfssGrid feature_net() {
  Builder net(12);
  Draw& draw = net.draw();
  const int image = net.tensor(onnx::kGmfssFullLevel, 16);
  const int out1 = net.tensor(0, 64), out2 = net.tensor(1, 128), out3 = net.tensor(2, 192);
  const int a = net.then(draw.conv(3, 64, 2, false, .3F, .2F), image);
  net.write(draw.conv(64, 64, 1, false, 1.F, .25F), a, -1, out1);
  const int b = net.then(draw.conv(64, 128, 2, false, 1.F, .3F), out1);
  net.write(draw.conv(128, 128, 1, false, 1.F, .1F), b, -1, out2);
  const int c = net.then(draw.conv(128, 192, 2, false, 1.F, .15F), out2);
  net.write(draw.conv(192, 192, 1, false, 1.F, .2F), c, -1, out3);
  return net.grid();
}

GmfssGrid metric_net() {
  Builder net(13);
  Draw& draw = net.draw();
  const int in = net.tensor(0, 16), out = net.tensor(0, 8);
  int t = net.then(draw.conv(14, 64), in);
  for (int i = 0; i < 3; ++i) t = net.then(draw.conv(64, 64, 1, false, .25F), t, t);
  onnx::GmfssGridConv last = draw.conv(64, 2, 1, false, .25F);
  for (float& w : last.weights) w *= .25F;  // tanh far from its ends
  net.write(std::move(last), t, -1, out);
  return net.grid();
}

}  // namespace

TEST_CASE("Native GMFSS: a GridNet at random weights against its convolutions in double",
          "[backend_cuda][cuda][gmfss][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  const GmfssGrid grid = grid_net();
  // Motions of zero: each pixel goes to its own place, whatever its weight.
  Draw draw(21);
  std::array<Values, 2> images;
  std::array<std::array<Values, 3>, 2> features;
  for (std::size_t side = 0; side < 2; ++side) {
    images[side] = draw.values(kHeight, kWidth, 3, 1.F);
    for (int l = 0; l < 3; ++l)
      features[side][static_cast<std::size_t>(l)] = draw.values(kHeight >> l, kWidth >> l, 64 * (l + 1), 1.F);
  }
  const Values rife = draw.values(kHeight, kWidth, 3, 1.F);
  std::vector<Values> tensors{joined(joined(images[0], rife), images[1])};
  for (std::size_t l = 0; l < 3; ++l) tensors.push_back(joined(features[0][l], features[1][l]));
  replay(grid, tensors);
  Values& want = tensors.back();
  for (double& v : want.v) v = std::clamp(v, 0., 1.);

  std::string error;
  const auto net = gpu::cuda::GmfssNativeNet::create(grid, kHeight, kWidth, nullptr, error);
  INFO(error);
  REQUIRE(net != nullptr);
  std::vector<OnCard> held;
  std::array<gpu::cuda::splat::Side, 2> sides;
  for (std::size_t side = 0; side < 2; ++side) {
    sides[side].image = held.emplace_back(images[side]).data();
    for (std::size_t l = 0; l < 3; ++l) {
      const int height = kHeight >> l, width = kWidth >> l;
      sides[side].features[l] = held.emplace_back(features[side][l], Layout::kGroups).data();
      sides[side].motions[l] = held.emplace_back(Values(height, width, 3)).data();
    }
  }
  const OnCard out(2 * kHeight, 2 * kWidth, 3);
  const std::vector<std::uint16_t> middle = packed(rife, Layout::kPlanes, 3);
  REQUIRE(cudaMemcpy(net->inputs().middle(), middle.data(), middle.size() * 2, cudaMemcpyHostToDevice) ==
          cudaSuccess);
  REQUIRE(net->inputs().index(nullptr, sides, .5F) == cudaSuccess);
  REQUIRE(net->run(nullptr, sides, out.data()) == cudaSuccess);
  const Values got = out.read();
  check_node("gmfss.grid", got.v, want.v, kNmse);
  check_node("gmfss.grid.edges", edges(got), edges(want), kNmse);
}

TEST_CASE("Native GMFSS: a FeatureNet and a MetricNet at random weights against their convolutions in double",
          "[backend_cuda][cuda][gmfss][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  const onnx::GmfssPairNets nets{.features = feature_net(), .metric = metric_net()};
  std::string error;
  const auto net = gpu::cuda::GmfssPairNativeNet::create(nets, kHeight, kWidth, nullptr, error);
  INFO(error);
  REQUIRE(net != nullptr);
  Draw draw(22);

  std::vector<Values> tensors{draw.values(2 * kHeight, 2 * kWidth, 3, 1.F)};
  replay(nets.features, tensors);
  const OnCard image(tensors[0]);
  const std::array<OnCard, 3> levels{OnCard(kHeight, kWidth, 64, Layout::kGroups),
                                     OnCard(kHeight / 2, kWidth / 2, 128, Layout::kGroups),
                                     OnCard(kHeight / 4, kWidth / 4, 192, Layout::kGroups)};
  REQUIRE(net->features(nullptr, image.data(), {{levels[0].data(), levels[1].data(), levels[2].data()}}) ==
          cudaSuccess);
  for (std::size_t l = 0; l < levels.size(); ++l)
    check_node("gmfss.features." + std::to_string(l + 1), levels[l].read().v, tensors[l + 1].v, kNmse);

  tensors = {draw.values(kHeight, kWidth, onnx::kGmfssMetricPlanes, 1.F)};
  replay(nets.metric, tensors);
  const OnCard in(tensors[0]);
  std::vector<OnCard> motion;
  for (int k = 0; k < 6; ++k) motion.emplace_back(kHeight >> k % 3, kWidth >> k % 3, 3);
  gpu::cuda::GmfssPairMotion out;
  for (std::size_t k = 0; k < 6; ++k) out.motion[k] = motion[k].data();
  REQUIRE(net->metric(nullptr, in.data(), out) == cudaSuccess);
  const Values& metric = tensors[onnx::kGmfssMetricOutput];
  for (int side = 0; side < 2; ++side) {
    Values want = slice(metric, side, 1);
    for (double& v : want.v) v = std::tanh(v) * static_cast<double>(onnx::kGmfssMetricScale);
    for (int l = 0; l < 3; ++l) {
      // The mean of the four pixels around the centre of each square of 2^l pixels.
      Values level(kHeight >> l, kWidth >> l, 1);
      const int first = l == 2 ? 1 : 0, second = l == 0 ? 0 : first + 1;
      for (int y = 0; y < level.height; ++y)
        for (int x = 0; x < level.width; ++x)
          for (const int dy : {first, second})
            for (const int dx : {first, second})
              level.at(y, x, 0) += .25 * want.at((y << l) + dy, (x << l) + dx, 0);
      const Values got = motion[static_cast<std::size_t>(side * 3 + l)].read();
      check_node("gmfss.metric." + std::to_string(side) + "." + std::to_string(l + 1), slice(got, 2, 1).v,
                 level.v, kNmse);
    }
  }
}

}  // namespace kirari::test
