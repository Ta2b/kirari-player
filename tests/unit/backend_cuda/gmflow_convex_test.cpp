// GMFlow's convex upsampling on the card (nets/gmflow/net.h), with the convolutions of its mask, against its
// definition in double.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cuda_runtime_api.h>
#include <format>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "conv_reference.h"
#include "fenced.h"
#include "gpu/nvidia/kernels/conv/net.h"
#include "gpu/nvidia/nets/gmflow/net.h"
#include "node_parity.h"

namespace kirari::test {
namespace {

constexpr int kFeatures = 128, kHidden = 256, kDirections = 2, kFactor = 4, kPixels = kFactor * kFactor,
              kNeighbors = 9;

struct Size {
  int height, width;
  std::size_t cells() const { return static_cast<std::size_t>(height) * static_cast<std::size_t>(width); }
};

// Random weights, features and flows, the logits about two apart: a few neighbours share each pixel.
struct Case {
  Size size;
  std::vector<float> features, flow;
  onnx::GmfssGridConv first;  // the flow, then the features; its ReLU included
  std::vector<float> mask, offsets;

  Case(Size of, Draw& draw)
      : size(of),
        features(draw.numbers(kDirections * of.cells() * kFeatures, 4.F)),
        flow(draw.numbers(kDirections * of.cells() * 2, 20.F)),
        first(draw.conv(kFeatures + 2, kHidden, 1, false, 1.F, 0.F)),
        mask(draw.numbers(kNeighbors * kPixels * kHidden, .115F)),
        offsets(draw.numbers(kNeighbors * kPixels, 1.F)) {}

  onnx::GmflowUpsampler weights() const {
    return {.first = {.kernel = 3,
                      .cin = first.cin,
                      .cout = first.cout,
                      .weights = first.weights,
                      .bias = first.bias},
            .mask = {
                .kernel = 1, .cin = kHidden, .cout = kNeighbors * kPixels, .weights = mask, .bias = offsets}};
  }
  const float* flow_of(int direction, int y, int x) const {
    return flow.data() + 2 * (static_cast<std::size_t>(direction) * size.cells() +
                              static_cast<std::size_t>(y) * static_cast<std::size_t>(size.width) +
                              static_cast<std::size_t>(x));
  }
};

Values hidden_layer(const Case& c, int direction) {
  Values in(c.size.height, c.size.width, kFeatures + 2);
  const float* feature = c.features.data() + static_cast<std::size_t>(direction) * c.size.cells() * kFeatures;
  for (int y = 0; y < c.size.height; ++y)
    for (int x = 0; x < c.size.width; ++x) {
      for (int i = 0; i < 2; ++i) in.at(y, x, i) = static_cast<double>(c.flow_of(direction, y, x)[i]);
      for (int i = 0; i < kFeatures; ++i) in.at(y, x, 2 + i) = static_cast<double>(*feature++);
    }
  return convolved(c.first, in, nullptr);
}

// Four times the mean of the flows around a cell by the softmax of their logits; zero outside the image.
std::array<double, 2> pixel(const Case& c, const Values& hidden, int direction, int y, int x, int sub) {
  std::array<double, kNeighbors> logits{};
  for (int tap = 0; tap < kNeighbors; ++tap) {
    const auto channel = static_cast<std::size_t>(tap * kPixels + sub);
    double& logit = logits[static_cast<std::size_t>(tap)];
    logit = static_cast<double>(c.offsets[channel]);
    for (int i = 0; i < kHidden; ++i)
      logit +=
          static_cast<double>(c.mask[channel * kHidden + static_cast<std::size_t>(i)]) * hidden.at(y, x, i);
  }
  const double top = std::ranges::max(logits);
  double total = 0.;
  std::array<double, 2> sum{};
  for (int tap = 0; tap < kNeighbors; ++tap) {
    const double weight = std::exp(logits[static_cast<std::size_t>(tap)] - top);
    total += weight;
    const int from_y = y + tap / 3 - 1, from_x = x + tap % 3 - 1;
    if (from_y < 0 || from_y >= c.size.height || from_x < 0 || from_x >= c.size.width) continue;
    const float* const flow = c.flow_of(direction, from_y, from_x);
    for (std::size_t i = 0; i < 2; ++i) sum[i] += weight * static_cast<double>(flow[i]);
  }
  return {kFactor * sum[0] / total, kFactor * sum[1] / total};
}

std::vector<double> enlarged(const Case& c) {
  const std::size_t plane = c.size.cells() * kPixels;
  std::vector<double> out(kDirections * 2 * plane);
  for (int direction = 0; direction < kDirections; ++direction) {
    const Values hidden = hidden_layer(c, direction);
    double* const to = out.data() + 2 * static_cast<std::size_t>(direction) * plane;
    for (int y = 0; y < c.size.height; ++y)
      for (int x = 0; x < c.size.width; ++x)
        for (int sub = 0; sub < kPixels; ++sub) {
          const auto [u, v] = pixel(c, hidden, direction, y, x, sub);
          const auto at = static_cast<std::size_t>((kFactor * y + sub / kFactor) * kFactor * c.size.width +
                                                   kFactor * x + sub % kFactor);
          to[at] = u;
          to[plane + at] = v;
        }
  }
  return out;
}

}  // namespace

// 36 × 60: the cells are cut between the SMs of any card.
TEST_CASE("Native GMFlow: convex upsampling against its definition in double",
          "[backend_cuda][cuda][gmfss][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  // The resident form adds up the hidden layer in f16.
  constexpr double kNmse = 1e-6, kResidentNmse = 1e-5;
  for (const Size size : {Size{1, 1}, Size{5, 7}, Size{17, 31}, Size{36, 60}}) {
    Draw draw(59);
    const Case c(size, draw);
    const std::vector<double> want = enlarged(c);
    for (const bool layers : {false, true}) {
      std::string error;
      const auto net = layers
                           ? gpu::cuda::make_layer_convex(c.weights(), size.height, size.width, error)
                           : gpu::cuda::GmflowConvexNet::create(c.weights(), size.height, size.width, error);
      INFO(error);
      REQUIRE(net != nullptr);
      const FencedHalves features(c.features),
          workspace(static_cast<std::size_t>(net->workspace_bytes()) / 2);
      const FencedFloats flow(c.flow), out(want.size());
      REQUIRE(net->run(nullptr, features.get(), flow.get(), workspace.get(), out.get()) == cudaSuccess);
      check_node(std::format("gmflow.convex{}.{}x{}", layers ? ".layers" : "", size.height, size.width),
                 out.read(), want, layers || !gpu::cuda::resident::supported() ? kNmse : kResidentNmse);
      static_cast<void>(workspace.read());
    }
  }
}

}  // namespace kirari::test
