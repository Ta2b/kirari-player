// GMFlow's matchings on the card, global (nets/gmflow/net.h) and local (nets/gmflow/kernels.h), and the
// propagations of the flow that follow them, against the softmax written out in double, token by token.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "conv_reference.h"
#include "fenced.h"
#include "gpu/nvidia/kernels/conv/net.h"
#include "gpu/nvidia/nets/gmflow/kernels.h"
#include "gpu/nvidia/nets/gmflow/net.h"
#include "node_parity.h"

namespace kirari::test {
namespace {

constexpr int kModel = 128, kDirections = 2;

struct Size {
  int height, width;
  std::size_t area() const { return static_cast<std::size_t>(height) * static_cast<std::size_t>(width); }
};

std::string named(const char* what, Size size) {
  return std::string(what) + "." + std::to_string(size.height) + "x" + std::to_string(size.width);
}

// The softmax of the products of a token with others, and the mean of their values it weighs.
class Mean {
 public:
  explicit Mean(const float* query) : query_(query) {}
  // key null: zero, whose value is zero too.
  void add(const float* key, double x, double y) {
    double sum = 0.;
    if (key != nullptr)
      for (int c = 0; c < kModel; ++c) sum += static_cast<double>(query_[c]) * static_cast<double>(key[c]);
    seen_.push_back({sum / std::sqrt(kModel), x, y});
  }
  std::pair<double, double> value() const {
    const double top = std::ranges::max_element(seen_, {}, &One::score)->score;
    double total = 0., x = 0., y = 0.;
    for (const One& one : seen_) {
      const double weight = std::exp(one.score - top);
      total += weight, x += weight * one.x, y += weight * one.y;
    }
    return {x / total, y / total};
  }

 private:
  struct One {
    double score, x, y;
  };
  const float* query_;
  std::vector<One> seen_;
};

// The neighbours of each token, up to `radius` away: matching keeps those of the image, propagation counts
// those outside as zero.
std::vector<double> among_neighbours(Size size, const std::vector<float>& query,
                                     const std::vector<float>& keys, const std::vector<float>& flow,
                                     int radius, bool propagation) {
  std::vector<double> out;
  for (int direction = 0; direction < kDirections; ++direction) {
    const std::size_t base = static_cast<std::size_t>(direction) * size.area();
    const auto at = [&](int y, int x) {
      return base + static_cast<std::size_t>(y) * static_cast<std::size_t>(size.width) +
             static_cast<std::size_t>(x);
    };
    for (int y = 0; y < size.height; ++y)
      for (int x = 0; x < size.width; ++x) {
        Mean mean(query.data() + at(y, x) * kModel);
        for (int dy = -radius; dy <= radius; ++dy)
          for (int dx = -radius; dx <= radius; ++dx) {
            const int ny = y + dy, nx = x + dx;
            const bool inside = ny >= 0 && ny < size.height && nx >= 0 && nx < size.width;
            if (!propagation) {
              if (inside) mean.add(keys.data() + at(ny, nx) * kModel, dx, dy);
            } else if (inside) {
              const float* const v = flow.data() + 2 * at(ny, nx);
              mean.add(keys.data() + at(ny, nx) * kModel, static_cast<double>(v[0]),
                       static_cast<double>(v[1]));
            } else {
              mean.add(nullptr, 0., 0.);
            }
          }
        const auto [fx, fy] = mean.value();
        const float* const initial = flow.data() + 2 * at(y, x);
        out.push_back(fx + (propagation ? 0. : static_cast<double>(initial[0])));
        out.push_back(fy + (propagation ? 0. : static_cast<double>(initial[1])));
      }
  }
  return out;
}

// All the tokens of the other image (matching: the mean of their places, less one's own) or of the same one
// (propagation: the mean of their flows).
std::vector<double> among_all(Size size, const std::vector<float>& query, const std::vector<float>& keys,
                              const std::vector<float>& flow, bool propagation) {
  std::vector<double> out;
  const auto width = static_cast<std::size_t>(size.width);
  for (std::size_t direction = 0; direction < kDirections; ++direction) {
    const std::size_t base = direction * size.area();
    const std::size_t from = propagation ? base : (1 - direction) * size.area();
    for (std::size_t token = 0; token < size.area(); ++token) {
      Mean mean(query.data() + (base + token) * kModel);
      for (std::size_t other = 0; other < size.area(); ++other) {
        const float* const v = propagation ? flow.data() + 2 * (from + other) : nullptr;
        mean.add(keys.data() + (from + other) * kModel,
                 propagation ? static_cast<double>(v[0]) : static_cast<double>(other % width),
                 propagation ? static_cast<double>(v[1]) : static_cast<double>(other / width));
      }
      const auto [x, y] = mean.value();
      out.push_back(x - (propagation ? 0. : static_cast<double>(token % width)));
      out.push_back(y - (propagation ? 0. : static_cast<double>(token / width)));
    }
  }
  return out;
}

// W · x + b for each token: what the card computes, or takes for computed.
std::vector<float> projected(const onnx::GmflowProjection& by, const std::vector<float>& tokens) {
  std::vector<float> out(tokens.size());
  for (std::size_t token = 0; token < tokens.size(); token += kModel)
    for (std::size_t to = 0; to < kModel; ++to) {
      double sum = static_cast<double>(by.bias[to]);
      for (std::size_t from = 0; from < kModel; ++from)
        sum +=
            static_cast<double>(by.weights[to * kModel + from]) * static_cast<double>(tokens[token + from]);
      out[token + to] = static_cast<float>(sum);
    }
  return out;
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
      // In halves, the offsets round the projections.
      check_node(named((name + "gmflow.global_propagate").c_str(), size), out.read(), propagated,
                 v.exact ? 1e-9 : 3e-6);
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
