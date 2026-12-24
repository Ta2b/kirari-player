// GMFlow's transformer on the card (nets/gmflow/net.h), without a model: its six blocks at random weights,
// against the same ones in double, token by token: the softmax over the tokens of the window that were beside
// it before the shift, the merge, the norms, the MLP. With larger products of q by k, two tokens would vie
// for the whole of a softmax, and the roundings of the inputs alone would change the output. The version of
// the RTX 30 and later is also cut for other cards than the one that runs the test: fewer SMs, and an L2 so
// small that the regions go by waves.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <map>
#include <memory>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "backend_fixture.h"
#include "conv_reference.h"
#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/net.h"
#include "gpu/nvidia/nets/gmflow/net.h"
#include "node_parity.h"

namespace kirari::test {
namespace {

using gpu::cuda::DeviceBuffer;
using gpu::cuda::GmflowTransformerNet;

constexpr int kModel = onnx::kGmflowModel, kHidden = 1024;

constexpr std::size_t at(int i) {
  return static_cast<std::size_t>(i);
}

struct Network {
  onnx::GmflowAttention attention;
  onnx::GmflowMlp mlp;
};

// Weights such that the output of a product varies `gain` times as much as its input.
std::vector<float> weights(Draw& draw, int outputs, int inputs, double gain) {
  return draw.numbers(at(outputs * inputs), static_cast<float>(gain * std::sqrt(3. / inputs)));
}

Network random_network(std::array<int, 2> splits) {
  Draw draw(31);
  Network net;
  onnx::GmflowAttention& a = net.attention;
  a.scale = static_cast<float>(1. / std::sqrt(kModel));
  a.mask = -100.F;
  a.epsilon = 1e-5F;
  a.splits = splits;
  a.tensors = 1 + 3 * onnx::kGmflowBlocks;
  for (auto& block : a.centres) std::ranges::copy(draw.numbers(kModel, 1.F), block.begin());
  net.mlp.hidden = kHidden;
  const auto norm = [&](std::vector<float>& gamma, std::vector<float>& beta) {
    gamma = draw.numbers(kModel, .5F);
    for (float& g : gamma) g += 1.F;
    beta = draw.numbers(kModel, .5F);
  };
  for (int block = 0, x = 0; block < onnx::kGmflowBlocks; ++block) {
    const int self = 3 * block + 1, message = self + 1, out = self + 2;
    for (const bool cross : {false, true}) {
      onnx::GmflowAttentionLayer layer{.cross = cross, .shifted = block % 2 == 1};
      for (const double gain : {.8, .8, 1.}) {
        const std::vector<float> part = weights(draw, kModel, kModel, gain);
        layer.qkv.insert(layer.qkv.end(), part.begin(), part.end());
      }
      layer.merge = weights(draw, kModel, kModel, 1.);
      norm(layer.gamma, layer.beta);
      a.layers.push_back(std::move(layer));
    }
    a.ops.push_back({.layer = 2 * block, .query = x, .keys = x, .residual = true, .out = self});
    a.ops.push_back({.layer = 2 * block + 1,
                     .query = self,
                     .keys = x,
                     .other_half = true,
                     .message = -1,
                     .out = message});
    a.ops.push_back({.kind = onnx::GmflowAttnOpKind::kMlp, .query = self, .message = message, .out = out});
    a.output = x = out;

    onnx::GmflowMlpLayer& m = net.mlp.layers.emplace_back();
    m.w1 = weights(draw, kHidden, 2 * kModel, 1.);
    m.w2 = weights(draw, kModel, kHidden, 1.);
    norm(m.gamma, m.beta);
    for (const int scale : {0, 1}) net.mlp.uses.push_back({.scale = scale, .layer = block});
  }
  return net;
}

// The tokens of the images, [token][channel].
struct Tokens {
  int channels = kModel;
  std::vector<double> v;
  Tokens(std::size_t count, int depth) : channels(depth), v(count * at(depth)) {}
  std::size_t count() const { return v.size() / at(channels); }
  double* row(std::size_t token) { return v.data() + token * at(channels); }
  const double* row(std::size_t token) const { return v.data() + token * at(channels); }
};

// x · Wᵀ, W: [outputs][inputs] from `first` on.
Tokens product(const Tokens& x, const float* first, int outputs) {
  const int inputs = x.channels;
  std::vector<double> turned(at(inputs * outputs));
  for (int o = 0; o < outputs; ++o)
    for (int i = 0; i < inputs; ++i) turned[at(i * outputs + o)] = static_cast<double>(first[o * inputs + i]);
  Tokens y(x.count(), outputs);
  for (std::size_t token = 0; token < x.count(); ++token) {
    const double* const from = x.row(token);
    double* const to = y.row(token);
    for (int i = 0; i < inputs; ++i) {
      const double value = from[i];
      const double* const w = turned.data() + at(i * outputs);
      for (int o = 0; o < outputs; ++o) to[o] += value * w[o];
    }
  }
  return y;
}

void normalize(Tokens& x, const std::vector<float>& gamma, const std::vector<float>& beta, double epsilon) {
  for (std::size_t token = 0; token < x.count(); ++token) {
    double* const row = x.row(token);
    double mean = 0., variance = 0.;
    for (int c = 0; c < kModel; ++c) mean += row[c] / kModel;
    for (int c = 0; c < kModel; ++c) variance += (row[c] - mean) * (row[c] - mean) / kModel;
    for (int c = 0; c < kModel; ++c)
      row[c] = (row[c] - mean) / std::sqrt(variance + epsilon) * static_cast<double>(gamma[at(c)]) +
               static_cast<double>(beta[at(c)]);
  }
}

void add(Tokens& x, const Tokens& y) {
  for (std::size_t i = 0; i < x.v.size(); ++i) x.v[i] += y.v[i];
}

struct Grid {
  int images, height, width, splits;
};

// The tokens that look at one another: those of a window of the shifted image, less what the shift brought
// from the other end.
std::vector<std::vector<int>> regions(const Grid& g, bool shifted) {
  const int h = g.height / g.splits, w = g.width / g.splits;
  const int down = shifted ? h / 2 : 0, right = shifted ? w / 2 : 0;
  std::map<int, std::vector<int>> parts;
  for (int y = 0; y < g.height; ++y)
    for (int x = 0; x < g.width; ++x) {
      const int part = (y >= g.height - down ? 2 : 0) + (x >= g.width - right ? 1 : 0);
      parts[4 * (y / h * g.splits + x / w) + part].push_back((y + down) % g.height * g.width +
                                                             (x + right) % g.width);
    }
  std::vector<std::vector<int>> out;
  for (auto& [id, tokens] : parts) out.push_back(std::move(tokens));
  return out;
}

Tokens attend(const onnx::GmflowAttentionLayer& layer, const onnx::GmflowAttention& a, const Grid& g,
              const Tokens& queries, const Tokens& keys) {
  const Tokens q = product(queries, layer.qkv.data(), kModel);
  const Tokens k = product(keys, layer.qkv.data() + kModel * kModel, kModel);
  const Tokens v = product(keys, layer.qkv.data() + 2 * kModel * kModel, kModel);
  Tokens out(queries.count(), kModel);
  const int area = g.height * g.width;
  for (const std::vector<int>& region : regions(g, layer.shifted))
    for (int image = 0; image < g.images; ++image) {
      const int from = area * (layer.cross ? (image + g.images / 2) % g.images : image);
      for (const int token : region) {
        const double* const query = q.row(at(image * area + token));
        std::vector<double> s;
        for (const int other : region) {
          const double* const key = k.row(at(from + other));
          double sum = 0.;
          for (int c = 0; c < kModel; ++c) sum += query[c] * key[c];
          s.push_back(sum * static_cast<double>(a.scale));
        }
        const double top = *std::ranges::max_element(s);
        double total = 0.;
        for (double& e : s) total += e = std::exp(e - top);
        double* const to = out.row(at(image * area + token));
        for (std::size_t i = 0; i < region.size(); ++i) {
          const double* const value = v.row(at(from + region[i]));
          for (int c = 0; c < kModel; ++c) to[c] += s[i] / total * value[c];
        }
      }
    }
  Tokens merged = product(out, layer.merge.data(), kModel);
  normalize(merged, layer.gamma, layer.beta, static_cast<double>(a.epsilon));
  return merged;
}

Tokens replay(const Network& net, const Grid& g, Tokens x) {
  for (int block = 0; block < onnx::kGmflowBlocks; ++block) {
    Tokens self = attend(net.attention.layers[at(2 * block)], net.attention, g, x, x);
    add(self, x);
    const Tokens message = attend(net.attention.layers[at(2 * block + 1)], net.attention, g, self, x);
    Tokens both(self.count(), 2 * kModel);
    for (std::size_t token = 0; token < self.count(); ++token) {
      std::copy_n(self.row(token), kModel, both.row(token));
      std::copy_n(message.row(token), kModel, both.row(token) + kModel);
    }
    const onnx::GmflowMlpLayer& m = net.mlp.layers[at(block)];
    Tokens hidden = product(both, m.w1.data(), kHidden);
    for (double& h : hidden.v) h *= .5 * std::erfc(-h / std::numbers::sqrt2);
    x = product(hidden, m.w2.data(), kModel);
    normalize(x, m.gamma, m.beta, static_cast<double>(m.epsilon));
    add(x, self);
  }
  return x;
}

std::vector<double> run(const GmflowTransformerNet& net, const Tokens& x) {
  std::vector<std::uint16_t> halves(x.v.size());
  std::ranges::transform(x.v, halves.begin(),
                         [](double v) { return kernels::ref::float_to_half(static_cast<float>(v)); });
  const std::size_t bytes = halves.size() * sizeof(std::uint16_t);
  DeviceBuffer in, out, scratch;
  REQUIRE(in.upload(halves.data(), bytes) == cudaSuccess);
  REQUIRE(out.allocate(bytes) == cudaSuccess);
  REQUIRE(scratch.allocate(net.scratch_bytes()) == cudaSuccess);
  // Twice: what an SM leaves to another must be cleared for the next launch.
  for (int i = 0; i < 2; ++i)
    REQUIRE(net.run(nullptr, in.as<void>(), out.as<void>(), scratch.as<void>()) == cudaSuccess);
  REQUIRE(cudaMemcpy(halves.data(), out.as<void>(), bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
  std::vector<double> values(halves.size());
  std::ranges::transform(halves, values.begin(),
                         [](std::uint16_t h) { return static_cast<double>(kernels::ref::half_to_float(h)); });
  return values;
}

}  // namespace

TEST_CASE("Native GMFlow: six blocks at random weights against the same ones in double",
          "[backend_cuda][cuda][gmfss][parity]") {
  if (!has_cuda()) SKIP("no NVIDIA GPU");
  // The resident form compares the queries and the keys in 8 bits.
  constexpr double kNmse = 2e-5, kResidentNmse = 2e-4;
  Network network = random_network({1, 4});
  // At the eighth, the whole image, or its quarters once shifted; at the quarter, windows of twelve tokens;
  // then windows of an odd height, those of 1080p at the quarter.
  for (const Grid& g : {Grid{2, 16, 24, 1}, Grid{4, 12, 16, 4}, Grid{2, 18, 20, 2}}) {
    const int scale = g.images == 2 ? 0 : 1;
    const std::string name = "gmflow." + std::to_string(g.height) + "x" + std::to_string(g.width);
    network.attention.splits[at(scale)] = g.splits;
    Tokens x(at(g.images * g.height * g.width), kModel);
    x.v = Draw(32).values(1, 1, static_cast<int>(x.v.size()), 1.5F).v;
    const Tokens want = replay(network, g, x);

    std::string error;
    const auto net =
        GmflowTransformerNet::create(network.attention, network.mlp, scale, g.height, g.width, error);
    INFO(error);
    REQUIRE(net != nullptr);
    const bool resident = gpu::cuda::resident::supported();
    check_node(name, run(*net, x), want.v, resident ? kResidentNmse : kNmse);
    if (!resident) continue;
    const auto layers =
        gpu::cuda::make_layer_transformer(network.attention, network.mlp, scale, g.height, g.width, error);
    REQUIRE(layers != nullptr);
    check_node(name + ".layers", run(*layers, x), want.v, kNmse);
    gpu::cuda::bands::Card card;
    REQUIRE(gpu::cuda::resident::read_card(card, error));
    card.sms = std::min(card.sms, 5);
    const auto fewer = gpu::cuda::make_resident_transformer(network.attention, network.mlp, scale, g.height,
                                                            g.width, card, error);
    REQUIRE(fewer != nullptr);
    check_node(name + ".fewer", run(*fewer, x), want.v, kResidentNmse);
    card.cache = 2 << 20;
    const auto waves = gpu::cuda::make_resident_transformer(network.attention, network.mlp, scale, g.height,
                                                            g.width, card, error);
    REQUIRE(waves != nullptr);
    check_node(name + ".waves", run(*waves, x), want.v, kResidentNmse);
  }
}

}  // namespace kirari::test
