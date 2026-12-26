// NeuFlow v2 on the card (nets/neuflow/net.h) against the network written out (neuflow_reference.h), from the
// weights of a pair to the flow of each pixel; then an image kept for the next pair.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cuda_runtime_api.h>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "backend_fixture.h"
#include "fenced.h"
#include "gpu/nvidia/nets/neuflow/net.h"
#include "neuflow_reference.h"
#include "onnx/gmflow_onnx_view.h"
#include "onnx/neuflow_native.h"

namespace kirari::test {
namespace {

// Two images of a smooth pattern and a little noise, the second one moved.
std::vector<float> images_of(int height, int width, int seed) {
  std::mt19937 random(static_cast<unsigned>(seed));
  std::uniform_real_distribution<float> noise(-.05F, .05F);
  std::vector<float> out;
  for (int image = 0; image < 2; ++image)
    for (int c = 0; c < 3; ++c)
      for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
          const auto u = static_cast<float>(x + 5 * image + seed), v = static_cast<float>(y - 3 * image);
          out.push_back(std::clamp(
              .5F + .4F * std::sin(.19F * u + static_cast<float>(c)) * std::cos(.13F * v) + noise(random),
              0.F, 1.F));
        }
  return out;
}

float largest_gap(const std::vector<float>& a, const std::vector<float>& b) {
  float gap = 0.F;
  for (std::size_t i = 0; i < a.size(); ++i)
    gap = std::max(gap, std::isnan(a[i]) ? INFINITY : std::abs(a[i] - b[i]));
  return gap;
}

TEST_CASE("Native NeuFlow against the network written out", "[backend_cuda][cuda][gmfss][neuflow][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  // The refinements take both directions in one go, but at a sixteenth of 96 rows.
  const int height = GENERATE(64, 96), width = 160;
  CAPTURE(height);
  const auto model = neuflow::random_model();
  const auto weights = onnx::neuflow_weights(onnx::OnnxView(model));
  REQUIRE(weights.has_value());
  std::string error;
  const auto net = gpu::cuda::NeuflowNet::create(*weights, height, width, nullptr, error);
  INFO(error);
  REQUIRE(net != nullptr);

  const std::vector<float> first = images_of(height, width, 3);
  const std::vector<float> expected = neuflow::flow_of(model, first, height, width);
  const FencedHalves images(first);
  const FencedFloats flow(expected.size());
  REQUIRE(net->run(nullptr, images.get(), flow.get(), false, false) == cudaSuccess);
  const std::vector<float> found = flow.read();
  const float reach = std::abs(std::ranges::max(expected, {}, [](float v) { return std::abs(v); }));
  const float gap = largest_gap(found, expected);
  CAPTURE(reach, gap);
  CHECK(reach > 8.F);
  CHECK(gap < reach / 256.F);  // sums in FP16, of eleven bits, over some fifty layers

  // The second image comes first in the next pair: read again or kept, the same bits.
  std::vector<float> next = images_of(height, width, 11);
  std::copy(first.begin() + static_cast<std::ptrdiff_t>(first.size() / 2), first.end(), next.begin());
  const FencedHalves then(next);
  const FencedFloats kept(expected.size()), whole(expected.size());
  REQUIRE(net->run(nullptr, then.get(), kept.get(), true, true) == cudaSuccess);
  REQUIRE(net->run(nullptr, then.get(), whole.get(), false, false) == cudaSuccess);
  CHECK(kept.read() == whole.read());
}

}  // namespace
}  // namespace kirari::test
