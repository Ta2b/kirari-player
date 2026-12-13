#include "gpu/vulkan/backend/net/head_split.h"

#include <cstddef>
#include <cstdint>
#include <format>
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

}  // namespace kirari::gpu::vk::net
