// Fusion of FakeQuantInt8 (INT8 Q/DQ pairs) into neighboring convolutions: a Conv that reads or writes values
// rounded to the INT8 grid does it itself (ConvAttrs::in_quant and out_quant), without a kernel or an
// intermediate tensor for the rounding.
#include <algorithm>
#include <optional>

#include "lower/graph.h"
#include "lower/passes.h"

namespace kirari::lower {
namespace {

// Constant, scalar and positive scale of the FakeQuantInt8.
std::optional<float> constant_scale(const Graph& graph, const Node& node) {
  if (node.inputs.size() != 2 || node.inputs[1] == kNoTensor) return std::nullopt;
  const Tensor& scale = graph.tensors[node.inputs[1]];
  if (scale.kind != TensorKind::Constant || scale.value.f.size() != 1 || !(scale.value.f[0] > 0.0F))
    return std::nullopt;
  return scale.value.f[0];
}

bool plain_epilogue(const Epilogue& e) {
  return !e.residual && e.act == Activation::None && !e.gate && e.space == 0;
}

bool try_quant(Graph& graph, std::size_t n, GraphIndex& index) {
  const Node& quant = graph.nodes[n];
  if (quant.op != OpKind::FakeQuantInt8) return false;
  const auto scale = constant_scale(graph, quant);
  if (!scale) return false;
  const TensorId x = quant.inputs[0];
  const TensorId y = quant.outputs[0];

  // The Conv that alone reads y: it rounds its input.
  if (const auto reader = index.sole_reader(y)) {
    Node& conv = graph.nodes[*reader];
    auto* attrs = std::get_if<ConvAttrs>(&conv.attrs);
    if (conv.op == OpKind::Conv && attrs != nullptr && attrs->in_quant == 0.0F && conv.inputs[kConvX] == y) {
      conv.inputs[kConvX] = x;
      attrs->in_quant = *scale;
      graph.nodes.erase(graph.nodes.begin() + static_cast<std::ptrdiff_t>(n));
      return true;
    }
  }
  // Otherwise the Conv that produces x, of which this node is the only reader: it rounds its output.
  const std::size_t producer = index.producer(x);
  if (producer == kNoNode || index.sole_reader(x) != n) return false;
  Node& conv = graph.nodes[producer];
  auto* attrs = std::get_if<ConvAttrs>(&conv.attrs);
  if (conv.op != OpKind::Conv || attrs == nullptr || attrs->out_quant != 0.0F ||
      !plain_epilogue(attrs->epilogue) || conv.outputs[0] != x) {
    return false;
  }
  conv.outputs[0] = y;
  attrs->out_quant = *scale;
  graph.nodes.erase(graph.nodes.begin() + static_cast<std::ptrdiff_t>(n));
  return true;
}

}  // namespace

int fuse_int8_quant(Graph& graph) {
  int fused = 0;
  GraphIndex index(graph);
  for (std::size_t n = 0; n < graph.nodes.size();) {
    if (try_quant(graph, n, index)) {
      index.invalidate();
      ++fused;
    } else {
      ++n;
    }
  }
  return fused;
}

}  // namespace kirari::lower
