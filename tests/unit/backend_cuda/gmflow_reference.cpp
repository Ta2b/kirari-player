#include "gmflow_reference.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <map>
#include <numbers>
#include <utility>
#include <vector>

#include "conv_reference.h"

namespace kirari::test::gmflow {
namespace {

constexpr int kHidden = 1024;

constexpr std::size_t at(int i) {
  return static_cast<std::size_t>(i);
}

// Weights such that the output of a product varies `gain` times as much as its input.
std::vector<float> weights(Draw& draw, int outputs, int inputs, double gain) {
  return draw.numbers(at(outputs * inputs), static_cast<float>(gain * std::sqrt(3. / inputs)));
}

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

}  // namespace

// --- Transformer ---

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

// --- Matching and propagation of the flow ---

std::vector<double> among_neighbours(Size size, const std::vector<float>& query,
                                     const std::vector<float>& keys, const std::vector<float>& flow,
                                     int radius, bool propagation) {
  std::vector<double> out;
  for (int direction = 0; direction < kDirections; ++direction) {
    const std::size_t base = static_cast<std::size_t>(direction) * size.area();
    const auto place = [&](int y, int x) {
      return base + static_cast<std::size_t>(y) * static_cast<std::size_t>(size.width) +
             static_cast<std::size_t>(x);
    };
    for (int y = 0; y < size.height; ++y)
      for (int x = 0; x < size.width; ++x) {
        Mean mean(query.data() + place(y, x) * kModel);
        for (int dy = -radius; dy <= radius; ++dy)
          for (int dx = -radius; dx <= radius; ++dx) {
            const int ny = y + dy, nx = x + dx;
            const bool inside = ny >= 0 && ny < size.height && nx >= 0 && nx < size.width;
            if (!propagation) {
              if (inside) mean.add(keys.data() + place(ny, nx) * kModel, dx, dy);
            } else if (inside) {
              const float* const v = flow.data() + 2 * place(ny, nx);
              mean.add(keys.data() + place(ny, nx) * kModel, static_cast<double>(v[0]),
                       static_cast<double>(v[1]));
            } else {
              mean.add(nullptr, 0., 0.);
            }
          }
        const auto [fx, fy] = mean.value();
        const float* const initial = flow.data() + 2 * place(y, x);
        out.push_back(fx + (propagation ? 0. : static_cast<double>(initial[0])));
        out.push_back(fy + (propagation ? 0. : static_cast<double>(initial[1])));
      }
  }
  return out;
}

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

// --- Convex upsampling ---

std::vector<double> enlarged(Size size, const std::vector<double>& logits, const std::vector<float>& flow) {
  const std::size_t plane = size.area() * kFine;
  std::vector<double> out(kDirections * 2 * plane);
  for (int direction = 0; direction < kDirections; ++direction)
    for (int cell = 0; cell < size.height * size.width; ++cell) {
      const int y = cell / size.width, x = cell % size.width;
      const std::size_t image = static_cast<std::size_t>(direction) * size.area();
      const double* const own = logits.data() + (image + at(cell)) * at(kNeighbours * kFine);
      for (int sub = 0; sub < kFine; ++sub) {
        std::array<double, kNeighbours> score{};
        for (int tap = 0; tap < kNeighbours; ++tap) score[at(tap)] = own[tap * kFine + sub];
        const double top = std::ranges::max(score);
        double total = 0.;
        std::array<double, 2> sum{};
        for (int tap = 0; tap < kNeighbours; ++tap) {
          const double weight = std::exp(score[at(tap)] - top);
          total += weight;
          const int from_y = y + tap / 3 - 1, from_x = x + tap % 3 - 1;
          if (from_y < 0 || from_y >= size.height || from_x < 0 || from_x >= size.width) continue;
          const float* const v = flow.data() + 2 * (image + at(from_y * size.width + from_x));
          for (std::size_t i = 0; i < 2; ++i) sum[i] += weight * static_cast<double>(v[i]);
        }
        const std::size_t to =
            2 * static_cast<std::size_t>(direction) * plane +
            at((kFactor * y + sub / kFactor) * kFactor * size.width + kFactor * x + sub % kFactor);
        out[to] = kFactor * sum[0] / total;
        out[plane + to] = kFactor * sum[1] / total;
      }
    }
  return out;
}

}  // namespace kirari::test::gmflow
