#include "onnx/gmfss_pair_native.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "lower/onnx_model.h"
#include "onnx/gmflow_onnx_view.h"
#include "onnx/onnx_conv_node.h"

namespace kirari::onnx {
namespace {

namespace ir = lower::onnx;

std::unexpected<Refusal> missing(std::string detail) {
  return std::unexpected(
      Refusal{RefusalCode::FieldMissing, "native GMFSS: pair not recognized: " + std::move(detail)});
}

// A convolution read: its stored weights, and its nodes in the graph (the FeatureNet runs twice).
struct Read {
  GmfssGridConv conv;
  std::vector<const ir::Node*> nodes;
};

// The 3 × 3 convolution "gmfss.<name>" of stride stride, edge 1: its nodes, each with the expected
// attributes; ONNX weights [cout][cin][3][3] stored [cout][9][cin], and bias.
std::expected<Read, Refusal> read_conv(const OnnxView& view, std::string_view name, int stride) {
  const std::string weight_name = std::format("gmfss.{}.weight", name);
  const std::string bias_name = std::format("gmfss.{}.bias", name);
  const ir::Tensor* weight = view.constant(weight_name);
  const ir::Tensor* bias = view.constant(bias_name);
  if (weight == nullptr || bias == nullptr) return missing(std::format("weights or bias of {}", name));
  Read read{.nodes = onnx_convs_of(view, weight_name, bias_name, "Conv")};
  if (read.nodes.empty()) return missing(std::format("{}: Conv expected", name));
  for (const ir::Node* node : read.nodes) {
    if (const char* why = onnx_conv_problem(*node, 3, stride, 1); why != nullptr)
      return missing(std::format("{}: {} outside the expected 3×3 of stride {}", name, why, stride));
  }
  const std::vector<std::int64_t>& d = weight->dims;
  if (d.size() != 4 || d[2] != 3 || d[3] != 3) return missing(std::format("{}: 3×3 weights expected", name));
  GmfssGridConv& conv = read.conv;
  conv = {.cin = static_cast<int>(d[1]), .cout = static_cast<int>(d[0]), .stride = stride};
  const auto cin = static_cast<std::size_t>(conv.cin);
  const auto cout = static_cast<std::size_t>(conv.cout);
  const std::vector<float>& from = weight->floats;
  if (from.size() != cin * cout * 9 || bias->floats.size() != cout)
    return missing(std::format("{}: size of the weights or of the bias", name));
  conv.weights.resize(from.size());
  for (std::size_t o = 0; o < cout; ++o)
    for (std::size_t c = 0; c < cin; ++c)
      for (std::size_t t = 0; t < 9; ++t) conv.weights[(o * 9 + t) * cin + c] = from[(o * cin + c) * 9 + t];
  conv.bias = bias->floats;
  return read;
}

// The tensors the nodes of a convolution write.
std::vector<std::string_view> outputs(const Read& read) {
  std::vector<std::string_view> out;
  out.reserve(read.nodes.size());
  for (const ir::Node* node : read.nodes) out.emplace_back(node->outputs[0]);
  return out;
}

// The PReLU slope in front of each node of the convolution, the same everywhere; each PReLU reads a tensor of
// from (empty: any).
std::expected<float, Refusal> slope_before(const OnnxView& view, const Read& read, std::string_view name,
                                           const std::vector<std::string_view>& from) {
  std::optional<float> slope;
  for (const ir::Node* node : read.nodes) {
    const auto prelu = onnx_prelu(view, node->inputs[0]);
    if (!prelu || (slope && *slope != prelu->slope) ||
        (!from.empty() && std::ranges::find(from, prelu->input) == from.end()))
      return missing(std::format("{}: PReLU expected before the convolution, on the previous tensor", name));
    slope = prelu->slope;
  }
  if (!slope) return missing(std::format("{}: convolution without a node", name));
  return *slope;
}

// The new tensor of level, with the convolution's channels (padded to 16, or to 8 for a small output).
int add_tensor(GmfssGrid& grid, int level, int channels) {
  grid.tensors.push_back({.level = level, .channels = channels});
  return static_cast<int>(grid.tensors.size()) - 1;
}

int padded(int channels) {
  return channels <= 8 ? 8 : (channels + 15) / 16 * 16;
}

// FeatureNet: three blocks PReLU, stride-2 convolution, PReLU, convolution. The second PReLU moves to the
// output of the first convolution, the first to the read.
std::expected<GmfssGrid, Refusal> features(const OnnxView& view) {
  GmfssGrid grid;
  add_tensor(grid, kGmfssFullLevel, 16);
  constexpr std::array<int, kGmfssFeatureLevels> kChannels{64, 128, 192};
  for (int level = 0; level < kGmfssFeatureLevels; ++level)
    add_tensor(grid, level, kChannels[static_cast<std::size_t>(level)]);
  int from = kGmfssFeatureImage;
  std::vector<std::string_view> previous;  // the image: any tensor
  for (int b = 1; b <= kGmfssFeatureLevels; ++b) {
    const std::string name1 = std::format("feat_ext.block{}.1", b);
    const std::string name3 = std::format("feat_ext.block{}.3", b);
    auto first = read_conv(view, name1, 2);
    if (!first) return std::unexpected(std::move(first.error()));
    auto second = read_conv(view, name3, 1);
    if (!second) return std::unexpected(std::move(second.error()));
    auto s0 = slope_before(view, *first, name1, previous);
    if (!s0) return std::unexpected(std::move(s0.error()));
    auto s2 = slope_before(view, *second, name3, outputs(*first));
    if (!s2) return std::unexpected(std::move(s2.error()));
    previous = outputs(*second);
    first->conv.in_slope = *s0;
    first->conv.out_slope = *s2;
    const int temp = add_tensor(grid, b - 1, padded(first->conv.cout));
    grid.steps.push_back({.conv = std::move(first->conv), .from = from, .to = temp});
    grid.steps.push_back({.conv = std::move(second->conv), .from = temp, .to = b});
    from = b;
  }
  return grid;
}

// MetricNet: metric_in, three residuals (PReLU, convolution, plus the block's input), PReLU and metric_out.
// The tanh × 10 tail is that of the kernel that writes the metric into the motions.
std::expected<GmfssGrid, Refusal> metric(const OnnxView& view) {
  GmfssGrid grid;
  add_tensor(grid, 0, 16);
  const int out = add_tensor(grid, 0, 8);
  auto head = read_conv(view, "metricnet.metric_in", 1);
  if (!head) return std::unexpected(std::move(head.error()));
  int from = add_tensor(grid, 0, padded(head->conv.cout));
  std::vector<std::string_view> previous = outputs(*head);
  grid.steps.push_back({.conv = std::move(head->conv), .from = kGmfssMetricInput, .to = from});
  for (int i = 1; i <= 3; ++i) {
    const std::string name = std::format("metricnet.metric_net{}.1", i);
    auto conv = read_conv(view, name, 1);
    if (!conv) return std::unexpected(std::move(conv.error()));
    auto slope = slope_before(view, *conv, name, previous);
    if (!slope) return std::unexpected(std::move(slope.error()));
    // The residual: each output of the convolution is added to the tensor its PReLU read.
    std::vector<std::string_view> sums;
    for (const ir::Node* node : conv->nodes) {
      const auto prelu = onnx_prelu(view, node->inputs[0]);
      if (!prelu) return missing(name + ": PReLU expected before the convolution");
      const ir::Node* sum = onnx_sum_of(view, node->outputs[0], prelu->input);
      if (sum == nullptr) return missing(name + ": sum with the block input expected");
      sums.emplace_back(sum->outputs[0]);
    }
    previous = std::move(sums);
    conv->conv.in_slope = *slope;
    const int to = add_tensor(grid, 0, padded(conv->conv.cout));
    grid.steps.push_back({.conv = std::move(conv->conv), .from = from, .skip = from, .to = to});
    from = to;
  }
  auto last = read_conv(view, "metricnet.metric_out.1", 1);
  if (!last) return std::unexpected(std::move(last.error()));
  auto slope = slope_before(view, *last, "metricnet.metric_out.1", previous);
  if (!slope) return std::unexpected(std::move(slope.error()));
  if (last->conv.cout != 2) return missing("metric_out: two outputs expected");
  last->conv.in_slope = *slope;
  grid.steps.push_back({.conv = std::move(last->conv), .from = from, .to = out});
  return grid;
}

int level_after(int level, int stride) {
  if (stride == 1) return level;
  return level == kGmfssFullLevel ? 0 : level + 1;
}

std::expected<void, Refusal> check_step(const GmfssGrid& grid, const GmfssGridStep& step, bool image) {
  const GmfssGridTensor& in = grid.tensors[static_cast<std::size_t>(step.from)];
  const GmfssGridTensor& out = grid.tensors[static_cast<std::size_t>(step.to)];
  const GmfssGridConv& conv = step.conv;
  if (conv.transposed || step.shuffle || (conv.stride != 1 && conv.stride != 2))
    return std::unexpected(Refusal{RefusalCode::FieldMissing, "3 × 3 of stride 1 or 2 expected"});
  if (image && (conv.stride != 2 || conv.cin > 3))
    return std::unexpected(Refusal{RefusalCode::FieldMissing, "the frame: 3 channels, stride 2"});
  if ((conv.cin + 15) / 16 * 16 != in.channels)
    return std::unexpected(Refusal{RefusalCode::FieldMissing, "input channels"});
  if (level_after(in.level, conv.stride) != out.level)
    return std::unexpected(Refusal{RefusalCode::FieldMissing, "output size"});
  if (conv.cout > out.channels || out.channels > (conv.cout + 15) / 16 * 16 || out.channels % 8 != 0)
    return std::unexpected(Refusal{RefusalCode::FieldMissing, "output channels"});
  if (step.skip >= 0) {
    const GmfssGridTensor& skip = grid.tensors[static_cast<std::size_t>(step.skip)];
    if (skip.level != out.level || skip.channels != out.channels)
      return std::unexpected(Refusal{RefusalCode::FieldMissing, "residual"});
  }
  if (conv.weights.size() != static_cast<std::size_t>(conv.cout) * static_cast<std::size_t>(conv.cin) * 9U ||
      conv.bias.size() != static_cast<std::size_t>(conv.cout))
    return std::unexpected(Refusal{RefusalCode::FieldMissing, "weights"});
  return {};
}

// A network whose tensor 0 is the input (image: three planes) and tensors 1 to outputs the outputs.
std::expected<void, Refusal> check_net(const GmfssGrid& grid, std::string_view what, int outputs,
                                       bool image) {
  const auto count = static_cast<int>(grid.tensors.size());
  if (count <= outputs || grid.steps.empty()) return missing(std::format("{}: empty network", what));
  std::vector<bool> written(grid.tensors.size(), false);
  written[0] = true;
  for (std::size_t s = 0; s < grid.steps.size(); ++s) {
    const GmfssGridStep& step = grid.steps[s];
    const auto bad = [&](std::string_view why) {
      return missing(std::format("{}, convolution {}: {}", what, s, why));
    };
    if (step.from < 0 || step.from >= count || step.to < 1 || step.to >= count || step.skip >= count ||
        step.to == step.from || step.to == step.skip)
      return bad("tensors");
    if (!written[static_cast<std::size_t>(step.from)] ||
        (step.skip >= 0 && !written[static_cast<std::size_t>(step.skip)]))
      return bad("reads a tensor not yet written");
    if (step.skip == 0) return bad("the input is not a residual");
    const bool reads_image = image && step.from == 0;
    if (auto ok = check_step(grid, step, reads_image); !ok) return bad(ok.error().detail);
    written[static_cast<std::size_t>(step.to)] = true;
  }
  for (int i = 1; i <= outputs; ++i) {
    if (!written[static_cast<std::size_t>(i)])
      return missing(std::format("{}: output {} not written", what, i));
  }
  return {};
}

}  // namespace

std::expected<GmfssPairNets, Refusal> gmfss_pair_nets(std::span<const std::byte> pair) {
  auto parsed = ir::read_onnx(pair);
  if (!parsed) return std::unexpected(Refusal{RefusalCode::ModelUnreadable, parsed.error().detail});
  const OnnxView view(*parsed);
  auto feature_net = features(view);
  if (!feature_net) return std::unexpected(std::move(feature_net.error()));
  auto metric_net = metric(view);
  if (!metric_net) return std::unexpected(std::move(metric_net.error()));
  GmfssPairNets nets{.features = std::move(*feature_net), .metric = std::move(*metric_net)};
  if (auto ok = gmfss_pair_check(nets); !ok) return std::unexpected(std::move(ok.error()));
  return nets;
}

std::expected<void, Refusal> gmfss_pair_check(const GmfssPairNets& nets) {
  const auto image = nets.features.tensors.empty() ? GmfssGridTensor{} : nets.features.tensors.front();
  if (image.level != kGmfssFullLevel || image.channels != 16) return missing("FeatureNet: the input frame");
  if (auto ok = check_net(nets.features, "FeatureNet", kGmfssFeatureLevels, true); !ok) return ok;
  for (int level = 0; level < kGmfssFeatureLevels; ++level) {
    if (nets.features.tensors[static_cast<std::size_t>(level) + 1].level != level)
      return missing(std::format("FeatureNet: output {} outside its level", level + 1));
  }
  const auto input = nets.metric.tensors.empty() ? GmfssGridTensor{} : nets.metric.tensors.front();
  if (input.level != 0 || input.channels != 16) return missing("MetricNet: the input");
  if (auto ok = check_net(nets.metric, "MetricNet", kGmfssMetricOutput, false); !ok) return ok;
  const GmfssGridTensor& out = nets.metric.tensors[kGmfssMetricOutput];
  if (out.level != 0 || out.channels != 8) return missing("MetricNet: the output, 8 channels expected");
  return {};
}

}  // namespace kirari::onnx
