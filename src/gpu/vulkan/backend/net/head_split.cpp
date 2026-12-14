#include "gpu/vulkan/backend/net/head_split.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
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
  if (graph.inputs.size() != 1) return refuse(RefusalCode::GraphInvalid, "tête coupée : une entrée attendue");
  const lower::TensorId x = graph.inputs[0];
  const lower::Dims in = graph.tensors[x].dims;
  if (!graph.tensors[x].known || in.size() != 4)
    return refuse(RefusalCode::GraphInvalid, "tête coupée : entrée NCHW de forme connue attendue");
  const std::int64_t total = in[1];
  if (channels <= 0 || channels >= total)
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("tête coupée : {} canaux fixes pour une entrée de {}", channels, total));
  const std::vector<std::vector<std::size_t>> readers = lower::consumers(graph);
  if (readers[x].size() != 1)
    return refuse(RefusalCode::GraphInvalid, "tête coupée : un seul lecteur attendu");
  const std::size_t n = readers[x].front();
  lower::Node& conv = graph.nodes[n];
  const auto* attrs = std::get_if<lower::ConvAttrs>(&conv.attrs);
  const lower::Value* w = lower::constant_operand(graph, conv, kConvW);
  if (conv.op != lower::OpKind::Conv || attrs == nullptr || attrs->group != 1 || conv.inputs[kConvX] != x ||
      w == nullptr || w->dims.size() != 4 || w->dims[1] != total ||
      w->f.size() != lower::element_count(w->dims))
    return refuse(RefusalCode::GraphInvalid, "tête coupée : Conv sans groupes aux poids constants attendue");

  // Les poids des canaux gardés, dans l'ordre [sortie][entrée][kh][kw].
  const std::int64_t begin = fixed ? 0 : channels;
  const std::int64_t kept = fixed ? channels : total - channels;
  // Les canaux de bourrage, à poids nuls : l'appelant les écrit à zéro.
  const std::int64_t width = padded && !fixed ? lower::align_up(kept, 16) : kept;
  const auto taps = static_cast<std::size_t>(w->dims[2] * w->dims[3]);
  lower::Tensor sliced = graph.tensors[conv.inputs[kConvW]];
  sliced.name += fixed ? "/fixe" : "/temps";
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
    // La Conv seule, sans biais : le biais, le résiduel et l'activation restent à la suite.
    lower::Node head = std::move(graph.nodes[n]);
    head.inputs.resize(kConvB);
    graph.nodes = {std::move(head)};
    graph.outputs = {y};
  } else {
    lower::Tensor fixed_part = graph.tensors[y];
    fixed_part.name = "fixe";
    fixed_part.kind = lower::TensorKind::Input;
    const lower::TensorId s = lower::add_tensor(graph, std::move(fixed_part));
    lower::Tensor partial = graph.tensors[y];
    partial.name += "/temps";
    const lower::TensorId t = lower::add_tensor(graph, std::move(partial));
    graph.nodes[n].outputs[0] = t;
    graph.nodes.insert(graph.nodes.begin() + static_cast<std::ptrdiff_t>(n) + 1,
                       lower::Node{.name = graph.tensors[t].name + "/fixe",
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

namespace {

struct HeadNodes {
  std::size_t conv = 0;
  std::size_t act = 0;
};

// La Conv que read_head prend : 3 × 3, pas 2, marge 1, sans groupes ni dilatation, poids et biais
// constants, sur les in canaux de l'entrée x.
bool head_conv(const lower::Graph& graph, const lower::Node& conv, lower::TensorId x, std::int64_t in) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&conv.attrs);
  if (conv.op != lower::OpKind::Conv || attrs == nullptr || conv.inputs[lower::kConvX] != x) return false;
  if (attrs->group != 1 || attrs->strides != lower::Pair{2, 2} || attrs->dilations != lower::Pair{1, 1} ||
      attrs->pads != lower::Quad{1, 1, 1, 1} || attrs->auto_pad != lower::AutoPad::NotSet)
    return false;
  const lower::Value* w = lower::constant_operand(graph, conv, lower::kConvW);
  if (w == nullptr || w->dims != lower::Dims{w->dims.empty() ? 0 : w->dims[0], in, 3, 3} ||
      w->f.size() != lower::element_count(w->dims))
    return false;
  const lower::Value* b =
      conv.inputs.size() > lower::kConvB ? lower::constant_operand(graph, conv, lower::kConvB) : nullptr;
  return b != nullptr && b->f.size() == static_cast<std::size_t>(w->dims[0]);
}

// La ConvTranspose qui écrit la seule sortie du graphe, telle que read_tail la prend : 4 × 4, pas 2, marge 1,
// sans groupes ni dilatation, poids et biais constants.
std::expected<std::size_t, Refusal> find_tail(const lower::Graph& graph) {
  if (graph.outputs.size() != 1)
    return refuse(RefusalCode::GraphInvalid, "queue de RIFE : une sortie attendue");
  const lower::TensorId y = graph.outputs[0];
  const auto writer =
      std::ranges::find_if(graph.nodes, [y](const lower::Node& n) { return n.outputs[0] == y; });
  const auto* attrs =
      writer == graph.nodes.end() ? nullptr : std::get_if<lower::ConvTransposeAttrs>(&writer->attrs);
  if (attrs == nullptr || writer->op != lower::OpKind::ConvTranspose || attrs->group != 1 ||
      attrs->strides != lower::Pair{2, 2} || attrs->dilations != lower::Pair{1, 1} ||
      attrs->pads != lower::Quad{1, 1, 1, 1} || !attrs->output_shape.empty())
    return refuse(RefusalCode::GraphInvalid, "queue de RIFE : ConvTranspose 4 × 4 de pas 2 attendue");
  const lower::Value* w = lower::constant_operand(graph, *writer, lower::kConvW);
  const lower::Value* b = writer->inputs.size() > lower::kConvB
                              ? lower::constant_operand(graph, *writer, lower::kConvB)
                              : nullptr;
  if (w == nullptr || w->dims.size() != 4 || w->dims[2] != 4 || w->dims[3] != 4 ||
      w->f.size() != lower::element_count(w->dims) || b == nullptr ||
      b->f.size() != static_cast<std::size_t>(w->dims[1]))
    return refuse(RefusalCode::GraphInvalid, "queue de RIFE : poids 4 × 4 et biais constants attendus");
  return static_cast<std::size_t>(writer - graph.nodes.begin());
}

std::expected<HeadNodes, Refusal> find_head(const lower::Graph& graph) {
  if (graph.inputs.size() != 1)
    return refuse(RefusalCode::GraphInvalid, "tête de RIFE : une entrée attendue");
  const lower::TensorId x = graph.inputs[0];
  const lower::Dims& in = graph.tensors[x].dims;
  const std::vector<std::vector<std::size_t>> readers = lower::consumers(graph);
  if (in.size() != 4 || in[1] <= 0 || readers[x].size() != 1)
    return refuse(RefusalCode::GraphInvalid, "tête de RIFE : entrée NCHW lue par la seule tête attendue");
  const std::size_t n = readers[x].front();
  if (!head_conv(graph, graph.nodes[n], x, in[1]))
    return refuse(RefusalCode::GraphInvalid, "tête de RIFE : Conv 3 × 3 de pas 2 avec biais attendue");
  const lower::TensorId y = graph.nodes[n].outputs[0];
  if (readers[y].size() != 1 || graph.nodes[readers[y].front()].op != lower::OpKind::LeakyRelu)
    return refuse(RefusalCode::GraphInvalid, "tête de RIFE : LeakyRelu après la Conv attendue");
  return HeadNodes{.conv = n, .act = readers[y].front()};
}

}  // namespace

std::expected<ConvHead, Refusal> read_head(const lower::Graph& graph) {
  auto found = find_head(graph);
  if (!found) return std::unexpected(found.error());
  const lower::Node& conv = graph.nodes[found->conv];
  const lower::Value* w = lower::constant_operand(graph, conv, lower::kConvW);
  const lower::Value* b = lower::constant_operand(graph, conv, lower::kConvB);
  const auto* leaky = std::get_if<lower::LeakyReluAttrs>(&graph.nodes[found->act].attrs);
  return ConvHead{.out_channels = static_cast<int>(w->dims[0]),
                  .in_channels = static_cast<int>(w->dims[1]),
                  .weights = w->f,
                  .bias = b->f,
                  .alpha = leaky != nullptr ? leaky->alpha : lower::LeakyReluAttrs{}.alpha};
}

std::expected<void, Refusal> keep_output_channels(lower::Graph& graph, int channels) {
  if (graph.outputs.size() != 1)
    return refuse(RefusalCode::GraphInvalid, "sortie coupée : une sortie attendue");
  const lower::TensorId y = graph.outputs[0];
  const auto writer =
      std::ranges::find_if(graph.nodes, [y](const lower::Node& n) { return n.outputs[0] == y; });
  if (writer == graph.nodes.end() || writer->op != lower::OpKind::ConvTranspose)
    return refuse(RefusalCode::GraphInvalid, "sortie coupée : ConvTranspose attendue");
  const auto* attrs = std::get_if<lower::ConvTransposeAttrs>(&writer->attrs);
  const lower::Value* w = lower::constant_operand(graph, *writer, lower::kConvW);
  const lower::Value* b = writer->inputs.size() > lower::kConvB
                              ? lower::constant_operand(graph, *writer, lower::kConvB)
                              : nullptr;
  if (attrs == nullptr || attrs->group != 1 || !attrs->output_shape.empty() || w == nullptr ||
      w->dims.size() != 4 || w->f.size() != lower::element_count(w->dims) ||
      (b != nullptr && b->f.size() != static_cast<std::size_t>(w->dims[1])))
    return refuse(RefusalCode::GraphInvalid,
                  "sortie coupée : ConvTranspose sans groupes aux poids constants attendue");
  const std::int64_t total = w->dims[1];
  if (channels <= 0 || channels >= total)
    return refuse(RefusalCode::ShapeInvalid,
                  std::format("sortie coupée : {} canaux sur {}", channels, total));
  // Poids [entrée][sortie][kh][kw] : les channels premières sorties de chaque entrée.
  const auto taps = static_cast<std::size_t>(w->dims[2] * w->dims[3]);
  lower::Tensor weights = graph.tensors[writer->inputs[lower::kConvW]];
  weights.name += "/coupe";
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
    bias->name += "/coupe";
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
                  std::format("queue de RIFE : {} canaux sur {}", channels, total));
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
