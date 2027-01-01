// GMFlow's matchings on the card, global (nets/gmflow/net.h) and local (nets/gmflow/kernels.h), and the
// propagations of the flow that follow them, against the softmax written out in double (gmflow_reference.h),
// token by token.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cuda_runtime_api.h>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "conv_reference.h"
#include "fenced.h"
#include "gmflow_reference.h"
#include "gpu/nvidia/kernels/conv/net.h"
#include "gpu/nvidia/nets/gmflow/kernels.h"
#include "gpu/nvidia/nets/gmflow/net.h"
#include "node_parity.h"

namespace kirari::test {
namespace {

using gmflow::among_all;
using gmflow::among_neighbours;
using gmflow::kDirections;
using gmflow::kModel;
using gmflow::projected;
using gmflow::Size;

std::string named(const char* what, Size size) {
  return std::string(what) + "." + std::to_string(size.height) + "x" + std::to_string(size.width);
}

struct Inputs {
  std::vector<float> query, keys, flow;
  Inputs(Size size, int images, float reach) {
    Draw draw(41);
    const std::size_t area = size.area();
    query = draw.numbers(static_cast<std::size_t>(images) * area * kModel, reach);
    keys = draw.numbers(kDirections * area * kModel, reach);
    flow = draw.numbers(kDirections * area * 2, 20.F);
  }
};

// 0.8 and 5 e of spread between the scores: a flat softmax, then one that a few neighbours share.
TEST_CASE("Native GMFlow: local matching and propagation against the softmax in double",
          "[backend_cuda][cuda][gmfss][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  for (const Size size : {Size{1, 1}, Size{5, 7}, Size{9, 33}, Size{40, 48}, Size{144, 240}})
    for (const float reach : {1.5F, 4.F}) {
      const Inputs in(size, 2 * kDirections, reach);
      const FencedHalves tokens(in.query), queries(std::span(in.query).first(in.keys.size())), keys(in.keys);
      const FencedFloats flow(in.flow), out(in.flow.size());
      REQUIRE(gpu::cuda::launch_gmflow_local_match(nullptr, tokens.get(), flow.get(), size.height, size.width,
                                                   out.get()) == cudaSuccess);
      const std::vector<float> targets(
          in.query.begin() + static_cast<std::ptrdiff_t>(kDirections * size.area() * kModel), in.query.end());
      check_node(named("gmflow.local_match", size), out.read(),
                 among_neighbours(size, in.query, targets, in.flow, 4, false), 1e-10);
      REQUIRE(gpu::cuda::launch_gmflow_local_propagate(nullptr, queries.get(), keys.get(), flow.get(),
                                                       size.height, size.width, out.get()) == cudaSuccess);
      check_node(named("gmflow.local_propagate", size), out.read(),
                 among_neighbours(size, in.query, in.keys, in.flow, 1, true), 1e-10);
    }
}

// What eight bits hold exactly: multiples of a 32nd, the largest of each token 127 of them; and projections
// that only change the places and the signs of the channels, with offsets.
struct Exact {
  std::vector<float> tokens;
  onnx::GmflowPropagation projections;

  Exact(std::size_t count, Draw& draw) : tokens(count * kModel) {
    const std::vector<float> values = draw.numbers(tokens.size(), 126.F);
    std::ranges::transform(values, tokens.begin(), [](float v) { return std::round(v) / 32.F; });
    for (std::size_t token = 0; token < count; ++token)
      tokens[token * kModel + token % kModel] = (token % 2 == 0 ? 127.F : -127.F) / 32.F;
    projections.query = moved(37, draw);
    projections.keys = moved(91, draw);
  }

 private:
  static onnx::GmflowProjection moved(std::size_t step, Draw& draw) {
    onnx::GmflowProjection p{.weights = std::vector<float>(kModel * kModel, 0.F),
                             .bias = draw.numbers(kModel, .5F)};
    for (std::size_t to = 0; to < kModel; ++to)
      p.weights[to * kModel + (to * step + 5) % kModel] = to % 3 == 0 ? -1.F : 1.F;
    return p;
  }
};

// Tokens that change slowly from one to the next, the second image a field moved by 2.3 and −1.6 of them, as
// large as those of the transformer; and projections that mix all the channels.
struct Field {
  std::vector<float> tokens;
  onnx::GmflowPropagation projections;

  Field(Size size, Draw& draw) {
    const std::vector<float> across = draw.numbers(kModel, .35F), down = draw.numbers(kModel, .35F),
                             phase = draw.numbers(kModel, 3.14F);
    for (const auto& [right, below] : {std::pair{0.F, 0.F}, std::pair{2.3F, -1.6F}})
      for (int y = 0; y < size.height; ++y)
        for (int x = 0; x < size.width; ++x)
          for (std::size_t c = 0; c < kModel; ++c)
            tokens.push_back(3.8F * std::cos((static_cast<float>(x) + right) * across[c] +
                                             (static_cast<float>(y) + below) * down[c] + phase[c]));
    for (float& v : tokens) v = kernels::ref::half_to_float(kernels::ref::float_to_half(v));
    for (onnx::GmflowProjection* p : {&projections.query, &projections.keys})
      *p = {.weights = draw.numbers(kModel * kModel, .14F), .bias = draw.numbers(kModel, .5F)};
  }
};

// Both versions of the matching, that of the card first.
struct Version {
  const char* name;
  bool exact;
  std::unique_ptr<gpu::cuda::GmflowGlobalNet> net;
};
std::vector<Version> versions(const onnx::GmflowPropagation& projections, Size size) {
  std::string error;
  std::vector<Version> out;
  if (gpu::cuda::resident::supported())
    out.push_back(
        {"8 bits", true, gpu::cuda::GmflowGlobalNet::create(projections, size.height, size.width, error)});
  out.push_back({"halves", false, gpu::cuda::make_layer_global(projections, size.height, size.width, error)});
  for (const Version& v : out) {
    INFO(v.name << ": " << error);
    REQUIRE(v.net != nullptr);
  }
  return out;
}

}  // namespace

// 36 × 60: the passes of an image are cut between the SMs of any card.
TEST_CASE("Native GMFlow: global matching and propagation of tokens that 8 bits hold",
          "[backend_cuda][cuda][gmfss][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  for (const Size size : {Size{1, 1}, Size{5, 7}, Size{17, 31}, Size{36, 60}}) {
    Draw draw(43);
    const Exact in(kDirections * size.area(), draw);
    const std::vector<float> flows = draw.numbers(kDirections * size.area() * 2, 20.F);
    const std::vector<float> query = projected(in.projections.query, in.tokens),
                             keys = projected(in.projections.keys, query);
    const std::vector<double> matched = among_all(size, in.tokens, in.tokens, flows, false),
                              propagated = among_all(size, query, keys, flows, true);
    for (const Version& v : versions(in.projections, size)) {
      const std::string name = std::string(v.name) + ".";
      const FencedHalves tokens(in.tokens), scratch(v.net->scratch_bytes() / 2);
      const FencedFloats flow(flows), out(flows.size());
      REQUIRE(v.net->match(nullptr, tokens.get(), scratch.get(), out.get()) == cudaSuccess);
      check_node(named((name + "gmflow.global_match").c_str(), size), out.read(), matched, 1e-9);
      REQUIRE(v.net->propagate(nullptr, tokens.get(), flow.get(), scratch.get(), out.get()) == cudaSuccess);
      // In halves, the FP16 projection and INT8 global_propagate round the projections.
      check_node(named((name + "gmflow.global_propagate").c_str(), size), out.read(), propagated,
                 v.exact ? 1e-9 : 5e-4);
      static_cast<void>(scratch.read());
    }
  }
}

// The rounding of the keys, once corrected, leaves 8e-7 of a matching: 6e-6 without the correction, 2e-5 with
// its sign changed.
TEST_CASE("Native GMFlow: global matching and propagation rounded to 8 bits",
          "[backend_cuda][cuda][gmfss][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  if (!gpu::cuda::resident::supported()) SKIP("an RTX 20 matches in halves");
  for (const Size size : {Size{17, 31}, Size{36, 60}}) {
    Draw draw(47);
    const Field in(size, draw);
    const std::vector<float> flows = draw.numbers(kDirections * size.area() * 2, 20.F);
    const std::vector<float> query = projected(in.projections.query, in.tokens),
                             keys = projected(in.projections.keys, query);
    const Version v = std::move(versions(in.projections, size).front());
    const FencedHalves tokens(in.tokens), scratch(v.net->scratch_bytes() / 2);
    const FencedFloats flow(flows), out(flows.size());
    REQUIRE(v.net->match(nullptr, tokens.get(), scratch.get(), out.get()) == cudaSuccess);
    check_node(named("rounded.gmflow.global_match", size), out.read(),
               among_all(size, in.tokens, in.tokens, flows, false), 2e-6);
    REQUIRE(v.net->propagate(nullptr, tokens.get(), flow.get(), scratch.get(), out.get()) == cudaSuccess);
    check_node(named("rounded.gmflow.global_propagate", size), out.read(),
               among_all(size, query, keys, flows, true), 5e-3);
  }
}

// Scores beyond the exponentials: no motion, or the flow that the token had, never an infinity.
TEST_CASE("Native GMFlow: global matching and propagation of scores too large",
          "[backend_cuda][cuda][gmfss][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  if (!gpu::cuda::resident::supported()) SKIP("an RTX 20 looks for the largest score");
  constexpr Size kSize{5, 7};
  Draw draw(53);
  const Field in(kSize, draw);
  std::vector<float> large = in.tokens;
  for (float& v : large) v *= 16.F;
  const std::vector<float> flows = draw.numbers(kDirections * kSize.area() * 2, 20.F);
  const Version v = std::move(versions(in.projections, kSize).front());
  const FencedHalves tokens(large), scratch(v.net->scratch_bytes() / 2);
  const FencedFloats flow(flows), out(flows.size());
  REQUIRE(v.net->match(nullptr, tokens.get(), scratch.get(), out.get()) == cudaSuccess);
  CHECK(out.read() == std::vector<float>(flows.size(), 0.F));
  REQUIRE(v.net->propagate(nullptr, tokens.get(), flow.get(), scratch.get(), out.get()) == cudaSuccess);
  const std::vector<float> propagated = out.read();
  CHECK(std::ranges::all_of(propagated, [](float f) { return std::isfinite(f); }));
}

}  // namespace kirari::test
