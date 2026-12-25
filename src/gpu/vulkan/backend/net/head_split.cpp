// A network split on its first Conv's input channels; the contract is in head_split.h.
#include "gpu/vulkan/backend/net/head_split.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "lower/graph.h"
#include "lower/passes.h"

namespace kirari::gpu::vk::net {

std::expected<void, Refusal> split_head(lower::Graph& graph, int channels, bool fixed, bool padded) {
  using lower::kConvB;
  using lower::kConvW;
  using lower::kConvX;
  if (graph.inputs.size() != 1) return refuse(RefusalCode::GraphInvalid, "cut head: one input expected");
  const lower::TensorId x = graph.inputs[0];
  const lower::Dims in = graph.tensors[x].dims;
  if (!graph.tensors[x].known || in.size() != 4)
    return refuse(RefusalCode::GraphInvalid, "cut head: NCHW input of known shape expected");
  const std::int64_t total = in[1];
  if (channels <= 0 || channels >= total)
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("cut head: {} fixed channels for an input of {}", channels, total));
  const std::vector<std::vector<std::size_t>> readers = lower::consumers(graph);
  if (readers[x].size() != 1) return refuse(RefusalCode::GraphInvalid, "cut head: a single reader expected");
  const std::size_t n = readers[x].front();
  lower::Node& conv = graph.nodes[n];
  const auto* attrs = std::get_if<lower::ConvAttrs>(&conv.attrs);
  const lower::Value* w = lower::constant_operand(graph, conv, kConvW);
  if (conv.op != lower::OpKind::Conv || attrs == nullptr || attrs->group != 1 || conv.inputs[kConvX] != x ||
      w == nullptr || w->dims.size() != 4 || w->dims[1] != total ||
      w->f.size() != lower::element_count(w->dims))
    return refuse(RefusalCode::GraphInvalid, "cut head: Conv without groups with constant weights expected");

  // The weights of the kept channels, in the order [output][input][kh][kw].
  const std::int64_t begin = fixed ? 0 : channels;
  const std::int64_t kept = fixed ? channels : total - channels;
  // The padding channels, with zero weights: the caller writes them as zero.
  const std::int64_t width = padded && !fixed ? lower::align_up(kept, 16) : kept;
  const auto taps = static_cast<std::size_t>(w->dims[2] * w->dims[3]);
  lower::Tensor sliced = graph.tensors[conv.inputs[kConvW]];
  sliced.name += fixed ? "/fixed" : "/time";
  sliced.dims[1] = width;
  sliced.value.dims[1] = width;
  sliced.value.f.clear();
  for (std::int64_t o = 0; o < w->dims[0]; ++o) {
    const auto row =
        w->f.begin() + static_cast<std::ptrdiff_t>((o * total + begin) * static_cast<std::int64_t>(taps));
    sliced.value.f.insert(sliced.value.f.end(), row,
                          row + static_cast<std::ptrdiff_t>(kept * static_cast<std::int64_t>(taps)));
    sliced.value.f.insert(sliced.value.f.end(), static_cast<std::size_t>(width - kept) * taps, 0.0F);
  }
  const lower::TensorId weights = lower::add_tensor(graph, std::move(sliced));
  graph.tensors[x].dims[1] = width;
  graph.nodes[n].inputs[kConvW] = weights;

  const lower::TensorId y = graph.nodes[n].outputs[0];
  if (fixed) {
    // The Conv alone, without bias: the bias, the residual and the activation stay after it.
    lower::Node head = std::move(graph.nodes[n]);
    head.inputs.resize(kConvB);
    graph.nodes = {std::move(head)};
    graph.outputs = {y};
  } else {
    lower::Tensor fixed_part = graph.tensors[y];
    fixed_part.name = "fixed";
    fixed_part.kind = lower::TensorKind::Input;
    const lower::TensorId s = lower::add_tensor(graph, std::move(fixed_part));
    lower::Tensor partial = graph.tensors[y];
    partial.name += "/time";
    const lower::TensorId t = lower::add_tensor(graph, std::move(partial));
    graph.nodes[n].outputs[0] = t;
    graph.nodes.insert(graph.nodes.begin() + static_cast<std::ptrdiff_t>(n) + 1,
                       lower::Node{.name = graph.tensors[t].name + "/fixed",
                                   .op = lower::OpKind::Add,
                                   .attrs = {},
                                   .inputs = {t, s},
                                   .outputs = {y}});
    graph.inputs.push_back(s);
  }
  (void)lower::eliminate_dead_code(graph);
  lower::compact(graph);
  return lower::validate(graph);
}

void fixed_part_as_nhwc(lower::Graph& graph) {
  const lower::TensorId fixed = graph.inputs.back();
  const std::vector<std::vector<std::size_t>> readers = lower::consumers(graph);
  if (readers[fixed].size() != 1) return;
  const lower::Node& conv = graph.nodes[readers[fixed].front()];
  if (conv.op == lower::OpKind::Conv && conv.inputs.size() > lower::kConvResidual &&
      conv.inputs[lower::kConvResidual] == fixed)
    graph.tensors[fixed].layout = lower::Layout::Nhwc16;
}

namespace {

// A Conv and the LeakyRelu that follows it.
struct ConvNodes {
  std::size_t conv = 0;
  std::size_t act = 0;
};

// The Conv that read_conv takes: 3 × 3, padding 1, without groups or dilation, constant weights and bias, on
// the in channels of x.
bool plain_conv(const lower::Graph& graph, const lower::Node& conv, lower::TensorId x, std::int64_t in,
                std::int64_t stride) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&conv.attrs);
  if (conv.op != lower::OpKind::Conv || attrs == nullptr || conv.inputs[lower::kConvX] != x) return false;
  if (attrs->group != 1 || attrs->strides != lower::Pair{stride, stride} ||
      attrs->dilations != lower::Pair{1, 1} || attrs->pads != lower::Quad{1, 1, 1, 1} ||
      attrs->auto_pad != lower::AutoPad::NotSet)
    return false;
  const lower::Value* w = lower::constant_operand(graph, conv, lower::kConvW);
  if (w == nullptr || w->dims != lower::Dims{w->dims.empty() ? 0 : w->dims[0], in, 3, 3} ||
      w->f.size() != lower::element_count(w->dims))
    return false;
  const lower::Value* b =
      conv.inputs.size() > lower::kConvB ? lower::constant_operand(graph, conv, lower::kConvB) : nullptr;
  return b != nullptr && b->f.size() == static_cast<std::size_t>(w->dims[0]);
}

// The ConvTranspose that writes the graph's only output, as read_tail takes it: 4 × 4, stride 2, padding 1,
// without groups or dilation, constant weights and bias.
std::expected<std::size_t, Refusal> find_tail(const lower::Graph& graph) {
  if (graph.outputs.size() != 1) return refuse(RefusalCode::GraphInvalid, "RIFE tail: one output expected");
  const lower::TensorId y = graph.outputs[0];
  const auto writer =
      std::ranges::find_if(graph.nodes, [y](const lower::Node& n) { return n.outputs[0] == y; });
  const auto* attrs =
      writer == graph.nodes.end() ? nullptr : std::get_if<lower::ConvTransposeAttrs>(&writer->attrs);
  if (attrs == nullptr || writer->op != lower::OpKind::ConvTranspose || attrs->group != 1 ||
      attrs->strides != lower::Pair{2, 2} || attrs->dilations != lower::Pair{1, 1} ||
      attrs->pads != lower::Quad{1, 1, 1, 1} || !attrs->output_shape.empty())
    return refuse(RefusalCode::GraphInvalid, "RIFE tail: 4 × 4 ConvTranspose of stride 2 expected");
  const lower::Value* w = lower::constant_operand(graph, *writer, lower::kConvW);
  const lower::Value* b = writer->inputs.size() > lower::kConvB
                              ? lower::constant_operand(graph, *writer, lower::kConvB)
                              : nullptr;
  if (w == nullptr || w->dims.size() != 4 || w->dims[2] != 4 || w->dims[3] != 4 ||
      w->f.size() != lower::element_count(w->dims) || b == nullptr ||
      b->f.size() != static_cast<std::size_t>(w->dims[1]))
    return refuse(RefusalCode::GraphInvalid, "RIFE tail: constant 4 × 4 weights and bias expected");
  return static_cast<std::size_t>(writer - graph.nodes.begin());
}

// The Conv of this stride that alone reads x, of `in` channels, and the LeakyRelu that alone reads it. A file
// as it is loaded only knows the shape of its inputs.
std::expected<ConvNodes, Refusal> find_conv(const lower::Graph& graph, lower::TensorId x, std::int64_t in,
                                            std::int64_t stride) {
  const std::vector<std::vector<std::size_t>> readers = lower::consumers(graph);
  if (readers[x].size() != 1)
    return refuse(RefusalCode::GraphInvalid, "cut layers: a tensor read by a Conv alone expected");
  const std::size_t n = readers[x].front();
  if (!plain_conv(graph, graph.nodes[n], x, in, stride))
    return refuse(RefusalCode::GraphInvalid,
                  std::format("cut layers: 3 × 3 Conv of stride {} with bias expected", stride));
  const lower::TensorId y = graph.nodes[n].outputs[0];
  if (readers[y].size() != 1 || graph.nodes[readers[y].front()].op != lower::OpKind::LeakyRelu)
    return refuse(RefusalCode::GraphInvalid, "cut layers: LeakyRelu after the Conv expected");
  return ConvNodes{.conv = n, .act = readers[y].front()};
}

// The channels of the graph's only input.
std::expected<std::int64_t, Refusal> input_channels(const lower::Graph& graph) {
  if (graph.inputs.size() != 1) return refuse(RefusalCode::GraphInvalid, "cut layers: one input expected");
  const lower::Dims& in = graph.tensors[graph.inputs[0]].dims;
  if (in.size() != 4 || in[1] <= 0)
    return refuse(RefusalCode::GraphInvalid, "cut layers: NCHW input expected");
  return in[1];
}

std::expected<ConvNodes, Refusal> find_head(const lower::Graph& graph) {
  const auto in = input_channels(graph);
  if (!in) return std::unexpected(in.error());
  return find_conv(graph, graph.inputs[0], *in, 2);
}

ConvHead read_conv(const lower::Graph& graph, const ConvNodes& found) {
  const lower::Node& conv = graph.nodes[found.conv];
  const lower::Value* w = lower::constant_operand(graph, conv, lower::kConvW);
  const lower::Value* b = lower::constant_operand(graph, conv, lower::kConvB);
  const auto* leaky = std::get_if<lower::LeakyReluAttrs>(&graph.nodes[found.act].attrs);
  return ConvHead{.out_channels = static_cast<int>(w->dims[0]),
                  .in_channels = static_cast<int>(w->dims[1]),
                  .weights = w->f,
                  .bias = b->f,
                  .alpha = leaky != nullptr ? leaky->alpha : lower::LeakyReluAttrs{}.alpha};
}

}  // namespace

std::expected<ConvHead, Refusal> read_head(const lower::Graph& graph) {
  auto found = find_head(graph);
  if (!found) return std::unexpected(found.error());
  return read_conv(graph, *found);
}

std::expected<ConvEncoder, Refusal> read_encoder(const lower::Graph& graph) {
  auto in = input_channels(graph);
  if (!in) return std::unexpected(in.error());
  ConvEncoder encoder;
  lower::TensorId x = graph.inputs[0];
  for (std::size_t l = 0; l < encoder.convs.size(); ++l) {
    auto found = find_conv(graph, x, *in, l == 0 ? 2 : 1);
    if (!found) return std::unexpected(found.error());
    encoder.convs[l] = read_conv(graph, *found);
    in = encoder.convs[l].out_channels;
    x = graph.nodes[found->act].outputs[0];
  }
  auto last = find_tail(graph);
  if (!last) return std::unexpected(last.error());
  if (graph.nodes[*last].inputs[lower::kConvX] != x || lower::consumers(graph)[x].size() != 1)
    return refuse(RefusalCode::GraphInvalid, "RIFE encoder: three Convs then a ConvTranspose expected");
  const lower::Value* w = lower::constant_operand(graph, graph.nodes[*last], lower::kConvW);
  auto tail = read_tail(graph, static_cast<int>(w->dims[1]));
  if (!tail) return std::unexpected(tail.error());
  encoder.tail = std::move(*tail);
  return encoder;
}

namespace {

// 3 × 3 Convs with bias one after the other, a LeakyRelu after each but the last one, the only layers of the
// graph; stride: that of the first one.
template <std::size_t N>
std::expected<std::array<ConvHead, N>, Refusal> read_convs(const lower::Graph& graph, std::int64_t stride) {
  auto in = input_channels(graph);
  if (!in) return std::unexpected(in.error());
  std::array<ConvHead, N> convs;
  lower::TensorId x = graph.inputs[0];
  for (std::size_t l = 0; l + 1 < N; ++l) {
    auto found = find_conv(graph, x, *in, l == 0 ? stride : 1);
    if (!found) return std::unexpected(found.error());
    convs[l] = read_conv(graph, *found);
    in = convs[l].out_channels;
    x = graph.nodes[found->act].outputs[0];
  }
  const std::vector<std::size_t> last = lower::consumers(graph)[x];
  if (last.size() != 1 || !plain_conv(graph, graph.nodes[last.front()], x, *in, 1) ||
      graph.outputs != std::vector<lower::TensorId>{graph.nodes[last.front()].outputs[0]})
    return refuse(RefusalCode::GraphInvalid, "cut layers: a last 3 × 3 Conv with bias expected");
  convs.back() = read_conv(graph, {.conv = last.front(), .act = last.front()});
  convs.back().alpha = 1.0F;
  return convs;
}

}  // namespace

std::expected<ConvConfidence, Refusal> read_confidence(const lower::Graph& graph) {
  return read_convs<3>(graph, 1);
}

std::expected<ConvTraits, Refusal> read_traits(const lower::Graph& graph) {
  return read_convs<4>(graph, 2);
}

std::expected<void, Refusal> keep_output_channels(lower::Graph& graph, int channels) {
  if (graph.outputs.size() != 1) return refuse(RefusalCode::GraphInvalid, "cut output: one output expected");
  const lower::TensorId y = graph.outputs[0];
  const auto writer =
      std::ranges::find_if(graph.nodes, [y](const lower::Node& n) { return n.outputs[0] == y; });
  if (writer == graph.nodes.end() || writer->op != lower::OpKind::ConvTranspose)
    return refuse(RefusalCode::GraphInvalid, "cut output: ConvTranspose expected");
  const auto* attrs = std::get_if<lower::ConvTransposeAttrs>(&writer->attrs);
  const lower::Value* w = lower::constant_operand(graph, *writer, lower::kConvW);
  const lower::Value* b = writer->inputs.size() > lower::kConvB
                              ? lower::constant_operand(graph, *writer, lower::kConvB)
                              : nullptr;
  if (attrs == nullptr || attrs->group != 1 || !attrs->output_shape.empty() || w == nullptr ||
      w->dims.size() != 4 || w->f.size() != lower::element_count(w->dims) ||
      (b != nullptr && b->f.size() != static_cast<std::size_t>(w->dims[1])))
    return refuse(RefusalCode::GraphInvalid,
                  "cut output: ConvTranspose without groups with constant weights expected");
  const std::int64_t total = w->dims[1];
  if (channels <= 0 || channels >= total)
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("cut output: {} channels out of {}", channels, total));
  // Weights [input][output][kh][kw]: the first channels outputs of each input.
  const auto taps = static_cast<std::size_t>(w->dims[2] * w->dims[3]);
  lower::Tensor weights = graph.tensors[writer->inputs[lower::kConvW]];
  weights.name += "/cut";
  weights.dims[1] = channels;
  weights.value.dims[1] = channels;
  weights.value.f.clear();
  for (std::int64_t i = 0; i < w->dims[0]; ++i) {
    const auto row = w->f.begin() + static_cast<std::ptrdiff_t>(i * total * static_cast<std::int64_t>(taps));
    weights.value.f.insert(weights.value.f.end(), row,
                           row + static_cast<std::ptrdiff_t>(channels * static_cast<std::int64_t>(taps)));
  }
  std::optional<lower::Tensor> bias;
  if (b != nullptr) {
    bias = graph.tensors[writer->inputs[lower::kConvB]];
    bias->name += "/cut";
    bias->dims = {channels};
    bias->value.dims = {channels};
    bias->value.f.resize(static_cast<std::size_t>(channels));
  }
  const auto n = static_cast<std::size_t>(writer - graph.nodes.begin());
  graph.nodes[n].inputs[lower::kConvW] = lower::add_tensor(graph, std::move(weights));
  if (bias) graph.nodes[n].inputs[lower::kConvB] = lower::add_tensor(graph, std::move(*bias));
  graph.tensors[y].dims[1] = channels;
  (void)lower::eliminate_dead_code(graph);
  lower::compact(graph);
  return lower::validate(graph);
}

std::expected<ConvTail, Refusal> read_tail(const lower::Graph& graph, int channels) {
  auto found = find_tail(graph);
  if (!found) return std::unexpected(found.error());
  const lower::Node& node = graph.nodes[*found];
  const lower::Value* w = lower::constant_operand(graph, node, lower::kConvW);
  const lower::Value* b = lower::constant_operand(graph, node, lower::kConvB);
  const std::int64_t total = w->dims[1];
  if (channels <= 0 || channels > total)
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("RIFE tail: {} channels out of {}", channels, total));
  ConvTail tail{.in_channels = static_cast<int>(w->dims[0]), .out_channels = channels};
  constexpr std::ptrdiff_t kTaps = 16;
  for (std::int64_t i = 0; i < w->dims[0]; ++i) {
    const auto row = w->f.begin() + static_cast<std::ptrdiff_t>(i * total) * kTaps;
    tail.weights.insert(tail.weights.end(), row, row + channels * kTaps);
  }
  tail.bias.assign(b->f.begin(), b->f.begin() + channels);
  return tail;
}

std::expected<void, Refusal> drop_tail(lower::Graph& graph) {
  auto found = find_tail(graph);
  if (!found) return std::unexpected(found.error());
  const lower::TensorId feature = graph.nodes[*found].inputs[lower::kConvX];
  graph.outputs = {feature};
  graph.nodes.erase(graph.nodes.begin() + static_cast<std::ptrdiff_t>(*found));
  (void)lower::eliminate_dead_code(graph);
  lower::compact(graph);
  return lower::validate(graph);
}

std::expected<void, Refusal> output_by_phase(lower::Graph& graph, int group) {
  auto found = find_tail(graph);
  if (!found) return std::unexpected(found.error());
  const lower::Node& tail = graph.nodes[*found];
  const lower::TensorId w_id = tail.inputs[lower::kConvW];
  const lower::TensorId b_id = tail.inputs[lower::kConvB];
  const std::int64_t cin = graph.tensors[w_id].value.dims[0];
  const std::int64_t total = graph.tensors[w_id].value.dims[1];
  if (total % 4 != 0 || group <= 0 || total / 4 > group)
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("output by phases: {} channels in groups of {}", total, group));
  const std::int64_t wide = std::int64_t{4} * group;
  constexpr std::int64_t kTaps = 16;
  // Copies: add_tensor grows graph.tensors, references would not hold.
  lower::Tensor weights = graph.tensors[w_id];
  lower::Tensor bias = graph.tensors[b_id];
  weights.name += "/phases";
  weights.dims[1] = wide;
  weights.value.dims[1] = wide;
  weights.value.f.assign(static_cast<std::size_t>(cin * wide * kTaps), 0.0F);
  bias.name += "/phases";
  bias.dims = {wide};
  bias.value.dims = {wide};
  bias.value.f.assign(static_cast<std::size_t>(wide), 0.0F);
  const std::vector<float>& w = graph.tensors[w_id].value.f;
  for (std::int64_t c = 0; c < total / 4; ++c) {
    for (std::int64_t p = 0; p < 4; ++p) {
      const std::int64_t from = (4 * c) + p;
      const std::int64_t to = (p * group) + c;
      bias.value.f[static_cast<std::size_t>(to)] =
          graph.tensors[b_id].value.f[static_cast<std::size_t>(from)];
      for (std::int64_t i = 0; i < cin; ++i) {
        const auto source = w.begin() + static_cast<std::ptrdiff_t>(((i * total) + from) * kTaps);
        std::copy(source, source + kTaps,
                  weights.value.f.begin() + static_cast<std::ptrdiff_t>(((i * wide) + to) * kTaps));
      }
    }
  }
  const lower::TensorId y = graph.outputs[0];
  lower::Tensor phases = graph.tensors[y];
  phases.name += "/phases";
  phases.dims[1] = wide;
  const std::string name = tail.name;
  const auto at = static_cast<std::ptrdiff_t>(*found);
  const lower::TensorId new_w = lower::add_tensor(graph, std::move(weights));
  const lower::TensorId new_b = lower::add_tensor(graph, std::move(bias));
  const lower::TensorId mid = lower::add_tensor(graph, std::move(phases));
  lower::Node& node = graph.nodes[*found];
  node.inputs[lower::kConvW] = new_w;
  node.inputs[lower::kConvB] = new_b;
  node.outputs[0] = mid;
  lower::Dims& out = graph.tensors[y].dims;
  out = {out[0], 4 * wide, out[2] / 2, out[3] / 2};
  graph.nodes.insert(graph.nodes.begin() + at + 1,
                     lower::Node{.name = name + "/s2d",
                                 .op = lower::OpKind::SpaceToDepth,
                                 .attrs = lower::BlockAttrs{.blocksize = 2, .mode = lower::BlockMode::Dcr},
                                 .inputs = {mid},
                                 .outputs = {y}});
  (void)lower::eliminate_dead_code(graph);
  lower::compact(graph);
  return lower::validate(graph);
}

std::expected<void, Refusal> drop_head(lower::Graph& graph) {
  auto found = find_head(graph);
  if (!found) return std::unexpected(found.error());
  const lower::TensorId y = graph.nodes[found->act].outputs[0];
  graph.tensors[y].kind = lower::TensorKind::Input;
  graph.inputs = {y};
  for (const std::size_t n : {std::max(found->conv, found->act), std::min(found->conv, found->act)})
    graph.nodes.erase(graph.nodes.begin() + static_cast<std::ptrdiff_t>(n));
  (void)lower::eliminate_dead_code(graph);
  lower::compact(graph);
  return lower::validate(graph);
}

}  // namespace kirari::gpu::vk::net
