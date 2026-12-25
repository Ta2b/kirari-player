// GMFlow's convex upsampling on the card (nets/gmflow/net.h), with the convolutions of its mask, against its
// definition in double (gmflow_reference.h).
#include <cstddef>
#include <cuda_runtime_api.h>
#include <format>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "conv_reference.h"
#include "fenced.h"
#include "gmflow_reference.h"
#include "gpu/nvidia/kernels/conv/net.h"
#include "gpu/nvidia/nets/gmflow/net.h"
#include "node_parity.h"

namespace kirari::test {
namespace {

using gmflow::kDirections;
using gmflow::Size;

constexpr int kFeatures = gmflow::kModel, kHidden = 256, kLogits = gmflow::kNeighbours * gmflow::kFine;

// Random weights, features and flows, the logits about two apart: a few neighbours share each pixel.
struct Case {
  Size size;
  std::vector<float> features, flow;
  onnx::GmfssGridConv first;  // the flow, then the features; its ReLU included
  std::vector<float> mask, offsets;

  Case(Size of, Draw& draw)
      : size(of),
        features(draw.numbers(kDirections * of.area() * kFeatures, 4.F)),
        flow(draw.numbers(kDirections * of.area() * 2, 20.F)),
        first(draw.conv(kFeatures + 2, kHidden, 1, false, 1.F, 0.F)),
        mask(draw.numbers(kLogits * kHidden, .115F)),
        offsets(draw.numbers(kLogits, 1.F)) {}

  onnx::GmflowUpsampler weights() const {
    return {.first = {.kernel = 3,
                      .cin = first.cin,
                      .cout = first.cout,
                      .weights = first.weights,
                      .bias = first.bias},
            .mask = {.kernel = 1, .cin = kHidden, .cout = kLogits, .weights = mask, .bias = offsets}};
  }
  const float* flow_of(int direction, int y, int x) const {
    return flow.data() + 2 * (static_cast<std::size_t>(direction) * size.area() +
                              static_cast<std::size_t>(y) * static_cast<std::size_t>(size.width) +
                              static_cast<std::size_t>(x));
  }
};

Values hidden_layer(const Case& c, int direction) {
  Values in(c.size.height, c.size.width, kFeatures + 2);
  const float* feature = c.features.data() + static_cast<std::size_t>(direction) * c.size.area() * kFeatures;
  for (int y = 0; y < c.size.height; ++y)
    for (int x = 0; x < c.size.width; ++x) {
      for (int i = 0; i < 2; ++i) in.at(y, x, i) = static_cast<double>(c.flow_of(direction, y, x)[i]);
      for (int i = 0; i < kFeatures; ++i) in.at(y, x, 2 + i) = static_cast<double>(*feature++);
    }
  return convolved(c.first, in, nullptr);
}

// The logits of the neighbours, cell by cell.
std::vector<double> logits(const Case& c) {
  std::vector<double> out;
  for (int direction = 0; direction < kDirections; ++direction) {
    const Values hidden = hidden_layer(c, direction);
    for (int y = 0; y < c.size.height; ++y)
      for (int x = 0; x < c.size.width; ++x)
        for (std::size_t channel = 0; channel < c.offsets.size(); ++channel) {
          double& logit = out.emplace_back(static_cast<double>(c.offsets[channel]));
          for (int i = 0; i < kHidden; ++i)
            logit += static_cast<double>(c.mask[channel * kHidden + static_cast<std::size_t>(i)]) *
                     hidden.at(y, x, i);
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
    const std::vector<double> want = gmflow::enlarged(size, logits(c), c.flow);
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
