#include "neuflow_reference.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <utility>

namespace kirari::test::neuflow {
namespace {

using lower::onnx::Model;
using lower::onnx::Tensor;

constexpr int kFeatures = 128, kContext = 64, kTokens = 192, kRadius = 4, kSide = 9, kFactor = 8;
constexpr int kIterations = 8;

std::size_t at(int i) {
  return static_cast<std::size_t>(i);
}

// --- Weights ---

class Draw {
 public:
  explicit Draw(Model& model) : model_(model) {}

  void tensor(std::string_view name, std::vector<std::int64_t> dims, float spread, float centre = 0.F) {
    const std::int64_t count = std::reduce(dims.begin(), dims.end(), std::int64_t{1}, std::multiplies<>());
    std::normal_distribution<float> value(centre, spread);
    Tensor& t = model_.graph.initializers.emplace_back();
    t.name = std::format("gmfss.flownet.{}", name);
    t.data_type = lower::onnx::kFloat16;
    t.dims = std::move(dims);
    t.floats.resize(static_cast<std::size_t>(count));
    std::ranges::generate(t.floats, [&] { return value(random_); });
  }
  void conv(std::string_view name, int cin, int cout, int kernel = 3, bool bias = true, float gain = 1.4F) {
    tensor(std::format("{}.weight", name), {cout, cin, kernel, kernel},
           gain / std::sqrt(static_cast<float>(cin * kernel * kernel)));
    if (bias) tensor(std::format("{}.bias", name), {cout}, .1F);
  }
  void pair(std::string_view name, int cin, int cout, int kernel = 3) {
    conv(std::format("{}.conv1", name), cin, cout, kernel);
    conv(std::format("{}.conv2", name), cout, cout);
  }
  void linear(std::string_view name, int cin, int cout, bool bias, float gain = 1.F) {
    tensor(std::format("{}.weight", name), {cin, cout}, gain / std::sqrt(static_cast<float>(cin)));
    if (bias) tensor(std::format("{}.bias", name), {cout}, .1F);
  }

 private:
  Model& model_;
  std::mt19937 random_{17};
};

void draw_refinement(Draw& draw, std::string_view name, int inner) {
  draw.conv(std::format("{}.conv1", name), kSide * kSide + 2 * kContext + 3, 2 * kContext, 3, false);
  draw.conv(std::format("{}.conv2", name), 2 * kContext, inner, 3, false);
  for (int i = 0; i < 5; ++i) draw.conv(std::format("{}.layers.{}", name, i), inner, inner, 3, false);
  draw.conv(std::format("{}.conv3", name), inner, kContext + 2, 3, true, .4F);
}

// --- Planes ---

struct Planes {
  int channels = 0, height = 0, width = 0;
  std::vector<float> v;

  Planes(int c, int h, int w) : channels(c), height(h), width(w), v(at(c) * at(h) * at(w), 0.F) {}
  int cells() const { return height * width; }
  float& operator()(int c, int y, int x) { return v[(at(c) * at(height) + at(y)) * at(width) + at(x)]; }
  float operator()(int c, int y, int x) const { return v[(at(c) * at(height) + at(y)) * at(width) + at(x)]; }
  float& cell(int c, int i) { return v[at(c) * at(cells()) + at(i)]; }
  float cell(int c, int i) const { return v[at(c) * at(cells()) + at(i)]; }
};
using Two = std::array<Planes, 2>;

Planes joined(const Planes& a, const Planes& b) {
  Planes out(a.channels + b.channels, a.height, a.width);
  std::ranges::copy(b.v, std::ranges::copy(a.v, out.v.begin()).out);
  return out;
}
Planes some(const Planes& from, int first, int count) {
  Planes out(count, from.height, from.width);
  std::copy_n(from.v.begin() + std::ptrdiff_t{first} * from.cells(), out.v.size(), out.v.begin());
  return out;
}
Planes twice(const Planes& from) {
  Planes out(from.channels, 2 * from.height, 2 * from.width);
  for (int c = 0; c < out.channels; ++c)
    for (int y = 0; y < out.height; ++y)
      for (int x = 0; x < out.width; ++x) out(c, y, x) = from(c, y / 2, x / 2);
  return out;
}
Planes halved(const Planes& from) {
  Planes out(from.channels, from.height / 2, from.width / 2);
  for (int c = 0; c < out.channels; ++c)
    for (int y = 0; y < out.height; ++y)
      for (int x = 0; x < out.width; ++x)
        out(c, y, x) = .25F * (from(c, 2 * y, 2 * x) + from(c, 2 * y, 2 * x + 1) + from(c, 2 * y + 1, 2 * x) +
                               from(c, 2 * y + 1, 2 * x + 1));
  return out;
}
Planes leaky(Planes x, float slope) {
  for (float& v : x.v) v = v < 0.F ? slope * v : v;
  return x;
}
float gelu(float x) {
  return .5F * x * (1.F + std::erf(x / std::sqrt(2.F)));
}

// --- Network ---

class Network {
 public:
  explicit Network(const Model& model) : model_(model) {}

  std::vector<float> run(const std::vector<float>& images, int height, int width) const {
    Two image{Planes(3, height, width), Planes(3, height, width)};
    const std::size_t one = image[0].v.size();
    for (std::size_t i = 0; i < 2; ++i)
      std::copy_n(images.begin() + static_cast<std::ptrdiff_t>(i * one), one, image[i].v.begin());
    std::array<std::pair<Planes, Planes>, 2> scales{backbone(image[0]), backbone(image[1])};
    Two tokens{std::move(scales[0].first), std::move(scales[1].first)};
    for (int i = 0; i < 2; ++i)
      tokens = {attended(i, tokens[0], tokens[1]), attended(i, tokens[1], tokens[0])};
    const std::vector<float>&scale = get("scale").floats, &shift = get("offset").floats;
    for (Planes& t : tokens)
      for (int c = 0; c < kTokens; ++c)
        for (int i = 0; i < t.cells(); ++i) t.cell(c, i) = t.cell(c, i) * scale[at(c)] + shift[at(c)];
    std::vector<float> out;
    for (std::size_t side = 0; side < 2; ++side) {
      const Planes flow = direction(tokens[side], tokens[1 - side], scales[side].second,
                                    scales[1 - side].second, image[side]);
      out.insert(out.end(), flow.v.begin(), flow.v.end());
    }
    return out;
  }

 private:
  const Tensor& get(std::string_view name) const {
    const std::string whole = std::format("gmfss.flownet.{}", name);
    return *std::ranges::find(model_.graph.initializers, whole, &Tensor::name);
  }
  bool has(std::string_view name) const {
    return std::ranges::contains(model_.graph.initializers, std::format("gmfss.flownet.{}", name),
                                 &Tensor::name);
  }

  Planes conv(std::string_view name, const Planes& in, int stride = 1, int border = 1) const {
    const Tensor& w = get(std::format("{}.weight", name));
    const auto cout = static_cast<int>(w.dims[0]), kernel = static_cast<int>(w.dims[2]);
    Planes out(cout, (in.height + 2 * border - kernel) / stride + 1,
               (in.width + 2 * border - kernel) / stride + 1);
    const float* weight = w.floats.data();
    for (int o = 0; o < cout; ++o)
      for (int i = 0; i < in.channels; ++i)
        for (int ky = 0; ky < kernel; ++ky)
          for (int kx = 0; kx < kernel; ++kx, ++weight)
            for (int y = 0; y < out.height; ++y) {
              const int from = y * stride + ky - border;
              if (from < 0 || from >= in.height) continue;
              for (int x = 0; x < out.width; ++x) {
                const int column = x * stride + kx - border;
                if (column >= 0 && column < in.width) out(o, y, x) += *weight * in(i, from, column);
              }
            }
    if (const std::string bias = std::format("{}.bias", name); has(bias))
      for (int o = 0; o < cout; ++o)
        for (int i = 0; i < out.cells(); ++i) out.cell(o, i) += get(bias).floats[at(o)];
    return out;
  }
  Planes pair(std::string_view name, const Planes& in, int stride = 1, int border = 1) const {
    const Planes first = leaky(conv(std::format("{}.conv1", name), in, stride, border), .1F);
    return leaky(conv(std::format("{}.conv2", name), first), .1F);
  }

  // At a sixteenth, with the place of each cell; at an eighth.
  std::pair<Planes, Planes> backbone(const Planes& image) const {
    const Planes half = halved(image), quarter = halved(half);
    Planes eighth = pair("backbone.block_cat_8", joined(pair("backbone.block_8_1", half, 4, 2),
                                                        pair("backbone.block_8_2", quarter, 2, 2)));
    const Planes sixteenth =
        pair("backbone.block_cat_16", joined(pair("backbone.block_16_1", halved(quarter), 2, 2),
                                             pair("backbone.block_8_16", eighth, 2, 2)));
    Planes place(2, sixteenth.height, sixteenth.width);
    for (int y = 0; y < place.height; ++y)
      for (int x = 0; x < place.width; ++x) {
        place(0, y, x) = static_cast<float>(y) - .5F * static_cast<float>(place.height);
        place(1, y, x) = static_cast<float>(x) - .5F * static_cast<float>(place.width);
      }
    return {joined(sixteenth, place), std::move(eighth)};
  }

  Planes linear(std::string_view name, const Planes& in) const {
    const Tensor& w = get(std::format("{}.weight", name));
    const auto cout = static_cast<int>(w.dims[1]);
    Planes out(cout, in.height, in.width);
    for (int i = 0; i < in.channels; ++i)
      for (int o = 0; o < cout; ++o)
        for (int cell = 0; cell < in.cells(); ++cell)
          out.cell(o, cell) += in.cell(i, cell) * w.floats[at(i) * at(cout) + at(o)];
    if (const std::string bias = std::format("{}.bias", name); has(bias))
      for (int o = 0; o < cout; ++o)
        for (int cell = 0; cell < in.cells(); ++cell) out.cell(o, cell) += get(bias).floats[at(o)];
    return out;
  }
  Planes normalised(std::string_view name, Planes x) const {
    const std::vector<float>&gain = get(std::format("{}.weight", name)).floats,
          &offset = get(std::format("{}.bias", name)).floats;
    for (int cell = 0; cell < x.cells(); ++cell) {
      double mean = 0., square = 0.;
      for (int c = 0; c < kTokens; ++c) mean += x.cell(c, cell);
      mean /= kTokens;
      for (int c = 0; c < kTokens; ++c) square += (x.cell(c, cell) - mean) * (x.cell(c, cell) - mean);
      const double inverse = 1. / std::sqrt(square / kTokens + 1e-5);
      for (int c = 0; c < kTokens; ++c)
        x.cell(c, cell) =
            static_cast<float>((x.cell(c, cell) - mean) * inverse * gain[at(c)] + offset[at(c)]);
    }
    return x;
  }
  Planes attended(int layer, const Planes& tokens, const Planes& others) const {
    const auto of = [&](std::string_view what) { return std::format("attention.{}.{}", layer, what); };
    const Planes q = linear(of("q_proj"), tokens), k = linear(of("k_proj"), others),
                 v = linear(of("v_proj"), others);
    Planes mixed(kTokens, q.height, q.width);
    for (int to = 0; to < q.cells(); ++to) {
      const std::vector<double> share = softmax(q, to, k);
      for (int c = 0; c < kTokens; ++c) {
        double sum = 0.;
        for (int from = 0; from < k.cells(); ++from) sum += share[at(from)] * v.cell(c, from);
        mixed.cell(c, to) = static_cast<float>(sum);
      }
    }
    const Planes message = normalised(of("norm1"), linear(of("merge"), mixed));
    Planes wide = linear(of("mlp1"), joined(tokens, message));
    std::ranges::transform(wide.v, wide.v.begin(), gelu);
    Planes out = normalised(of("norm2"), linear(of("mlp2"), wide));
    std::ranges::transform(out.v, tokens.v, out.v.begin(), std::plus<>());
    return out;
  }
  // The shares of all the cells of k for a cell of q.
  static std::vector<double> softmax(const Planes& q, int to, const Planes& k) {
    std::vector<double> share(at(k.cells()), 0.);
    for (int from = 0; from < k.cells(); ++from) {
      for (int c = 0; c < q.channels; ++c) share[at(from)] += double{q.cell(c, to)} * k.cell(c, from);
      share[at(from)] /= std::sqrt(static_cast<double>(q.channels));
    }
    const double top = std::ranges::max(share);
    double sum = 0.;
    for (double& s : share) sum += s = std::exp(s - top);
    for (double& s : share) s /= sum;
    return share;
  }

  // --- A direction ---

  Planes direction(const Planes& tokens, const Planes& others, const Planes& fine, const Planes& fine_others,
                   const Planes& image) const {
    const Planes context = leaky(some(tokens, 0, kContext), 0.F);
    const Planes coarse = some(tokens, kContext, kFeatures),
                 coarse_others = some(others, kContext, kFeatures);
    Planes flow(2, coarse.height, coarse.width), state(kContext, coarse.height, coarse.width);
    for (int cell = 0; cell < coarse.cells(); ++cell) {
      const std::vector<double> share = softmax(coarse, cell, coarse_others);
      double x = -(cell % coarse.width), y = -(cell / coarse.width);
      for (int from = 0; from < coarse.cells(); ++from) {
        x += share[at(from)] * (from % coarse.width);
        y += share[at(from)] * (from / coarse.width);
      }
      flow.cell(0, cell) = static_cast<float>(x), flow.cell(1, cell) = static_cast<float>(y);
    }
    refine("refine_s16", coarse, coarse_others, context, state, flow);
    flow = twice(flow);
    for (float& v : flow.v) v *= 2.F;
    const Planes merged = merge("merge_s8", some(fine, kContext, kFeatures), coarse);
    const Planes merged_others = merge("merge_s8", some(fine_others, kContext, kFeatures), coarse_others);
    const Planes still = merge("context_merge_s8", leaky(some(fine, 0, kContext), 0.F), context);
    state = Planes(kContext, merged.height, merged.width);
    for (int i = 0; i < kIterations; ++i) refine("refine_s8", merged, merged_others, still, state, flow);
    return enlarged(pair("conv_s8", image, kFactor, 0), flow);
  }
  Planes merge(std::string_view name, const Planes& fine, const Planes& coarse) const {
    Planes x = conv(std::format("{}.conv1", name), joined(fine, twice(coarse)));
    std::ranges::transform(x.v, x.v.begin(), gelu);
    return conv(std::format("{}.conv2", name), x);
  }

  // The correlation of a cell with a place of the other image between four cells.
  static float correlation(const Planes& of, int cell, const Planes& others, double x, double y) {
    const double x0 = std::floor(x), y0 = std::floor(y);
    double out = 0.;
    for (int k = 0; k < 4; ++k) {
      const double px = x0 + k % 2, py = y0 + k / 2;
      if (px < 0. || px >= others.width || py < 0. || py >= others.height) continue;
      double sum = 0.;
      for (int c = 0; c < kFeatures; ++c)
        sum += double{of.cell(c, cell)} * others(c, static_cast<int>(py), static_cast<int>(px));
      out += sum * (k % 2 != 0 ? x - x0 : 1. - x + x0) * (k / 2 != 0 ? y - y0 : 1. - y + y0);
    }
    return static_cast<float>(out / std::sqrt(static_cast<double>(kFeatures)));
  }
  void refine(std::string_view name, const Planes& of, const Planes& others, const Planes& context,
              Planes& state, Planes& flow) const {
    Planes around(kSide * kSide, of.height, of.width), radius(1, of.height, of.width);
    std::ranges::fill(radius.v, static_cast<float>(kRadius));
    for (int c = 0; c < around.channels; ++c)
      for (int cell = 0; cell < of.cells(); ++cell) {
        const double x = double{flow.cell(0, cell)} + cell % of.width + c / kSide - kRadius;
        const double y = double{flow.cell(1, cell)} + cell / of.width + c % kSide - kRadius;
        around.cell(c, cell) = correlation(of, cell, others, x, y);
      }
    Planes x = joined(joined(joined(joined(around, context), state), flow), radius);
    for (const std::string_view layer :
         {"conv1", "conv2", "layers.0", "layers.1", "layers.2", "layers.3", "layers.4"})
      x = leaky(conv(std::format("{}.{}", name, layer), x), .1F);
    x = conv(std::format("{}.conv3", name), x);
    for (int c = 0; c < 2; ++c)
      for (int cell = 0; cell < of.cells(); ++cell) flow.cell(c, cell) += x.cell(c, cell);
    state = some(x, 2, kContext);
    for (float& v : state.v) v = std::clamp(v, -4.F, 4.F);
  }

  Planes enlarged(const Planes& features, const Planes& flow) const {
    Planes logits = leaky(conv("upsample_s8.conv1", joined(flow, features)), 0.F);
    logits = conv("upsample_s8.conv3", leaky(conv("upsample_s8.conv2", logits), 0.F), 1, 0);
    Planes out(2, kFactor * flow.height, kFactor * flow.width);
    for (int y = 0; y < out.height; ++y)
      for (int x = 0; x < out.width; ++x) {
        const int row = y / kFactor, column = x / kFactor, pixel = y % kFactor * kFactor + x % kFactor;
        double total = 0.;
        std::array<double, 2> sum{};
        for (int tap = 0; tap < 9; ++tap) {
          const double share = std::exp(double{logits(tap * kFactor * kFactor + pixel, row, column)});
          const int py = row + tap / 3 - 1, px = column + tap % 3 - 1;
          total += share;
          if (py < 0 || py >= flow.height || px < 0 || px >= flow.width) continue;
          for (int c = 0; c < 2; ++c) sum[at(c)] += share * flow(c, py, px);
        }
        for (int c = 0; c < 2; ++c) out(c, y, x) = static_cast<float>(kFactor * sum[at(c)] / total);
      }
    return out;
  }

  const Model& model_;
};

}  // namespace

lower::onnx::Model random_model() {
  Model model;
  Draw draw(model);
  draw.pair("backbone.block_8_1", 3, 2 * kFeatures, 8);
  draw.pair("backbone.block_8_2", 3, kFeatures, 6);
  draw.pair("backbone.block_cat_8", 3 * kFeatures, kTokens);
  draw.pair("backbone.block_16_1", 3, kFeatures, 6);
  draw.pair("backbone.block_8_16", kTokens, kFeatures, 6);
  draw.pair("backbone.block_cat_16", 2 * kFeatures, kTokens - 2);
  for (int layer = 0; layer < 2; ++layer) {
    const std::string name = std::format("attention.{}", layer);
    draw.linear(name + ".q_proj", kTokens, kTokens, true, .4F);
    draw.linear(name + ".k_proj", kTokens, kTokens, true, .4F);
    draw.linear(name + ".v_proj", kTokens, kTokens, true);
    draw.linear(name + ".merge", kTokens, kTokens, true);
    draw.linear(name + ".mlp1", 2 * kTokens, 2 * kTokens, false);
    draw.linear(name + ".mlp2", 2 * kTokens, kTokens, false);
    for (const std::string_view norm : {"norm1", "norm2"}) {
      draw.tensor(std::format("{}.{}.weight", name, norm), {kTokens}, .2F, .5F);
      draw.tensor(std::format("{}.{}.bias", name, norm), {kTokens}, .1F);
    }
  }
  draw.tensor("scale", {1, kTokens, 1, 1}, .1F, .6F);
  draw.tensor("offset", {1, kTokens, 1, 1}, .1F);
  draw.conv("merge_s8.conv1", 2 * kFeatures, kFeatures, 3, false);
  draw.conv("merge_s8.conv2", kFeatures, kFeatures);
  draw.conv("context_merge_s8.conv1", 2 * kContext, kContext, 3, false);
  draw.conv("context_merge_s8.conv2", kContext, kContext);
  draw_refinement(draw, "refine_s16", kFeatures);
  draw_refinement(draw, "refine_s8", 96);
  draw.pair("conv_s8", 3, kFeatures, 8);
  draw.conv("upsample_s8.conv1", kFeatures + 2, 2 * kFeatures);
  draw.conv("upsample_s8.conv2", 2 * kFeatures, 4 * kFeatures);
  draw.conv("upsample_s8.conv3", 4 * kFeatures, 9 * kFactor * kFactor, 1);
  return model;
}

std::vector<float> flow_of(const Model& model, const std::vector<float>& images, int height, int width) {
  return Network(model).run(images, height, width);
}

}  // namespace kirari::test::neuflow
