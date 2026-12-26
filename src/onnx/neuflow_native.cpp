#include "onnx/neuflow_native.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "lower/onnx_model.h"

namespace kirari::onnx {
namespace {

constexpr std::string_view kStem = "backbone.block_8_1.conv1";

std::string full_name(std::string_view name) {
  return std::format("gmfss.flownet.{}", name);
}

// --- Tensors ---

// The weights as the graph stores them, [cout][cin][ky][kx].
struct Raw {
  int cin = 0, cout = 0, kernel = 0;
  std::vector<float> weights, bias;

  float at(int o, int i, int y, int x) const {
    if (y < 0 || y >= kernel || x < 0 || x >= kernel) return 0.F;
    const auto k = static_cast<std::size_t>(kernel);
    return weights
        [((static_cast<std::size_t>(o) * static_cast<std::size_t>(cin) + static_cast<std::size_t>(i)) * k +
          static_cast<std::size_t>(y)) *
             k +
         static_cast<std::size_t>(x)];
  }
};

// Reads what is asked, and keeps the name of the first tensor that is not there as expected: the caller reads
// everything, then asks once.
class Reader {
 public:
  explicit Reader(const OnnxView& view) : view_(view) {}
  const std::string& problem() const { return problem_; }

  std::vector<float> values(std::string_view name, std::initializer_list<std::int64_t> dims) {
    const std::string whole = full_name(name);
    const lower::onnx::Tensor* tensor = view_.constant(whole);
    std::size_t count = 1;
    for (const std::int64_t d : dims) count *= static_cast<std::size_t>(d);
    if (tensor != nullptr && std::ranges::equal(tensor->dims, dims) && tensor->floats.size() == count)
      return tensor->floats;
    if (problem_.empty()) problem_ = whole;
    return std::vector<float>(count, 0.F);
  }

  Raw conv(std::string_view name, int cin, int cout, int kernel, bool bias = true) {
    Raw raw{.cin = cin, .cout = cout, .kernel = kernel, .weights = {}, .bias = {}};
    raw.weights = values(std::format("{}.weight", name), {cout, cin, kernel, kernel});
    raw.bias = bias ? values(std::format("{}.bias", name), {cout})
                    : std::vector<float>(static_cast<std::size_t>(cout), 0.F);
    return raw;
  }

  // A linear layer, [inputs][outputs] in the graph.
  GmflowConv linear(std::string_view name, int cin, int cout, bool bias) {
    const std::vector<float> from = values(std::format("{}.weight", name), {cin, cout});
    GmflowConv out{.kernel = 1, .cin = cin, .cout = cout, .weights = {}, .bias = {}};
    out.weights.reserve(from.size());
    for (int o = 0; o < cout; ++o)
      for (int i = 0; i < cin; ++i)
        out.weights.push_back(
            from[static_cast<std::size_t>(i) * static_cast<std::size_t>(cout) + static_cast<std::size_t>(o)]);
    out.bias = bias ? values(std::format("{}.bias", name), {cout})
                    : std::vector<float>(static_cast<std::size_t>(cout), 0.F);
    return out;
  }

 private:
  const OnnxView& view_;
  std::string problem_;
};

// --- Shapes ---

// A 3 × 3 over the inputs that pick gives, first to last: input i of the result is input pick(i) of raw.
template <typename Pick>
GmfssGridConv plain(const Raw& raw, int inputs, float slope, const Pick& pick) {
  GmfssGridConv out{.cin = inputs, .cout = raw.cout, .weights = {}, .bias = raw.bias, .out_slope = slope};
  out.weights.reserve(static_cast<std::size_t>(raw.cout) * 9U * static_cast<std::size_t>(inputs));
  for (int o = 0; o < raw.cout; ++o)
    for (int tap = 0; tap < 9; ++tap)
      for (int i = 0; i < inputs; ++i) out.weights.push_back(raw.at(o, pick(i), tap / 3, tap % 3));
  return out;
}
GmfssGridConv plain(const Raw& raw, float slope) {
  return plain(raw, raw.cin, slope, [](int i) { return i; });
}

// The inputs [from, from + count) of raw alone; bias: only one of the parts has it.
GmfssGridConv part(const Raw& raw, int from, int count, bool bias, float slope) {
  GmfssGridConv out = plain(raw, count, slope, [&](int i) { return from + i; });
  if (!bias) out.bias.assign(out.bias.size(), 0.F);
  return out;
}

// The weights of raw, of stride stride and border border, over cells of stride × stride pixels:
// [cout][taps][cells].
std::vector<float> over_cells(const Raw& raw, int stride, int border, int side) {
  std::vector<float> out;
  const int reach = side / 2;
  out.reserve(static_cast<std::size_t>(raw.cout) * static_cast<std::size_t>(side * side) *
              static_cast<std::size_t>(stride * stride) * static_cast<std::size_t>(raw.cin));
  for (int o = 0; o < raw.cout; ++o)
    for (int tap = 0; tap < side * side; ++tap)
      for (int pixel = 0; pixel < stride * stride; ++pixel)
        for (int i = 0; i < raw.cin; ++i)
          out.push_back(raw.at(o, i, (tap / side - reach) * stride + pixel / stride + border,
                               (tap % side - reach) * stride + pixel % stride + border));
  return out;
}

GmfssGridConv celled(const Raw& raw, int stride, int border) {
  return {.cin = raw.cin * stride * stride,
          .cout = raw.cout,
          .weights = over_cells(raw, stride, border, 3),
          .bias = raw.bias,
          .out_slope = kNeuflowSlope};
}

GmflowConv pointwise(const Raw& raw) {
  return {.kernel = 1, .cin = raw.cin, .cout = raw.cout, .weights = raw.weights, .bias = raw.bias};
}

// --- Parts of the network ---

NeuflowPair stem(Reader& in, std::string_view name, int cin, int cout, int kernel, int stride) {
  return {.first = celled(in.conv(std::format("{}.conv1", name), cin, cout, kernel), stride, 2),
          .second = plain(in.conv(std::format("{}.conv2", name), cout, cout, 3), kNeuflowSlope)};
}

NeuflowAttention attention(Reader& in, int layer) {
  const std::string name = std::format("attention.{}", layer);
  const auto of = [&](std::string_view what) { return std::format("{}.{}", name, what); };
  NeuflowAttention out;
  out.projection = {
      .kernel = 1, .cin = kNeuflowTokens, .cout = 3 * kNeuflowTokens, .weights = {}, .bias = {}};
  for (const std::string_view what : {"q_proj", "k_proj", "v_proj"}) {
    const GmflowConv one = in.linear(of(what), kNeuflowTokens, kNeuflowTokens, true);
    out.projection.weights.insert(out.projection.weights.end(), one.weights.begin(), one.weights.end());
    out.projection.bias.insert(out.projection.bias.end(), one.bias.begin(), one.bias.end());
  }
  out.merge = in.linear(of("merge"), kNeuflowTokens, kNeuflowTokens, true);
  out.widen = in.linear(of("mlp1"), 2 * kNeuflowTokens, 2 * kNeuflowTokens, false);
  out.narrow = in.linear(of("mlp2"), 2 * kNeuflowTokens, kNeuflowTokens, false);
  out.message_gain = in.values(of("norm1.weight"), {kNeuflowTokens});
  out.message_offset = in.values(of("norm1.bias"), {kNeuflowTokens});
  out.gain = in.values(of("norm2.weight"), {kNeuflowTokens});
  out.offset = in.values(of("norm2.bias"), {kNeuflowTokens});
  return out;
}

NeuflowPair merged(Reader& in, std::string_view name, int channels) {
  return {.first = plain(in.conv(std::format("{}.conv1", name), 2 * channels, channels, 3, false), 1.F),
          .second = plain(in.conv(std::format("{}.conv2", name), channels, channels, 3), 1.F)};
}

// The graph reads the correlations, the context, the state, the flow, then the radius.
NeuflowRefine refine(Reader& in, std::string_view name, int inner) {
  const auto of = [&](std::string_view what) { return std::format("{}.{}", name, what); };
  constexpr int kContextAt = kNeuflowCorrelations, kStateAt = kContextAt + kNeuflowContext,
                kFlowAt = kStateAt + kNeuflowContext, kRadiusAt = kFlowAt + 2, kInputs = kRadiusAt + 1;
  const Raw first = in.conv(of("conv1"), kInputs, 2 * kNeuflowContext, 3, false);
  NeuflowRefine out;
  out.context = part(first, kContextAt, kNeuflowContext, false, 1.F);
  out.radius = part(first, kRadiusAt, 1, false, 1.F).weights;
  out.first = plain(first, kNeuflowMoving, kNeuflowSlope, [&](int i) {
    if (i < kNeuflowContext) return kStateAt + i;
    const int next = i - kNeuflowContext;
    return next < kNeuflowCorrelations ? next : kFlowAt + next - kNeuflowCorrelations;
  });
  out.inner.push_back(plain(in.conv(of("conv2"), 2 * kNeuflowContext, inner, 3, false), kNeuflowSlope));
  for (int i = 0; i < 5; ++i)
    out.inner.push_back(
        plain(in.conv(of(std::format("layers.{}", i)), inner, inner, 3, false), kNeuflowSlope));
  // The graph writes the correction, then the state.
  const Raw last = in.conv(of("conv3"), inner, kNeuflowContext + 2, 3);
  out.last = plain(last, 1.F);
  const std::ptrdiff_t correction = std::ssize(out.last.weights) / last.cout * 2;
  std::ranges::rotate(out.last.weights, out.last.weights.begin() + correction);
  std::ranges::rotate(out.last.bias, out.last.bias.begin() + 2);
  return out;
}

}  // namespace

bool has_neuflow(const OnnxView& pair) {
  return pair.constant(full_name(std::format("{}.weight", kStem))) != nullptr;
}

std::expected<NeuflowWeights, Refusal> neuflow_weights(const OnnxView& pair) {
  Reader in(pair);
  constexpr int kF = kNeuflowFeatures, kT = kNeuflowTokens;
  NeuflowWeights out;
  out.eighth_wide = stem(in, "backbone.block_8_1", 3, 2 * kF, 8, 4);
  out.eighth_narrow = stem(in, "backbone.block_8_2", 3, kF, 6, 2);
  const Raw eighth = in.conv("backbone.block_cat_8.conv1", 3 * kF, kT, 3);
  out.eighth_from_wide = part(eighth, 0, 2 * kF, false, 1.F);
  out.eighth_from_narrow = part(eighth, 2 * kF, kF, true, kNeuflowSlope);
  out.eighth_last = plain(in.conv("backbone.block_cat_8.conv2", kT, kT, 3), kNeuflowSlope);
  out.sixteenth_image = stem(in, "backbone.block_16_1", 3, kF, 6, 2);
  out.sixteenth_fold = stem(in, "backbone.block_8_16", kT, kF, 6, 2);
  const Raw sixteenth = in.conv("backbone.block_cat_16.conv1", 2 * kF, kT - 2, 3);
  out.sixteenth_from_image = part(sixteenth, 0, kF, false, 1.F);
  out.sixteenth_from_fold = part(sixteenth, kF, kF, true, kNeuflowSlope);
  out.sixteenth_last = plain(in.conv("backbone.block_cat_16.conv2", kT - 2, kT - 2, 3), kNeuflowSlope);
  for (int layer = 0; layer < 2; ++layer)
    out.attention[static_cast<std::size_t>(layer)] = attention(in, layer);
  out.scale = in.values("scale", {1, kT, 1, 1});
  out.shift = in.values("offset", {1, kT, 1, 1});
  out.features = merged(in, "merge_s8", kF);
  out.context = merged(in, "context_merge_s8", kNeuflowContext);
  out.coarse = refine(in, "refine_s16", 128);
  out.fine = refine(in, "refine_s8", 96);
  const Raw cells = in.conv("conv_s8.conv1", 3, kF, 8);
  out.image_cells = {.kernel = 1,
                     .cin = kNeuflowCells8,
                     .cout = kF,
                     .weights = over_cells(cells, kNeuflowFactor, 0, 1),
                     .bias = cells.bias};
  out.image_last = plain(in.conv("conv_s8.conv2", kF, kF, 3), kNeuflowSlope);
  out.image_last.in_slope = kNeuflowSlope;
  const Raw mask = in.conv("upsample_s8.conv1", kF + 2, 2 * kF, 3);
  out.mask_flow = part(mask, 0, 2, false, 0.F);
  out.mask_features = part(mask, 2, kF, true, 1.F);
  out.mask_next = plain(in.conv("upsample_s8.conv2", 2 * kF, 4 * kF, 3), 0.F);
  out.mask_last = pointwise(in.conv("upsample_s8.conv3", 4 * kF, 9 * kNeuflowFactor * kNeuflowFactor, 1));
  if (!in.problem().empty())
    return refuse(RefusalCode::ModelMismatch, "native NeuFlow: pair not recognized: " + in.problem());
  return out;
}

}  // namespace kirari::onnx
