#include "lower/onnx_int8.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "kernels/ref/half.h"
#include "lower/int8.h"
#include "lower/ops.h"

namespace kirari::lower::onnx {
namespace {

const Tensor* find_initializer(const Graph& graph, const std::string& name) {
  const auto it = std::ranges::find(graph.initializers, name, &Tensor::name);
  return it == graph.initializers.end() ? nullptr : &*it;
}

// INT8 zero points all zero (scalar or one per channel): the only ones the fusion can absorb. Without a zero
// point, ONNX quantizes to UINT8: nothing.
bool int8_zero(const Graph& graph, const Node& node) {
  if (node.inputs.size() != 3) return false;
  const Tensor* zero = find_initializer(graph, node.inputs[2]);
  return zero != nullptr && zero->data_type == kInt8 &&
         std::ranges::all_of(zero->floats, [](float v) { return v == 0.0F; });
}

float on_grid(float v, float s) {
  return round_to_int8(v / s) * s;
}

// q × scale as DequantizeLinear computes it: in the scale's type (FLOAT or FLOAT16).
float dequantized(float q, float scale, std::int32_t type) {
  const float v = q * scale;
  return type == kFloat16 ? kernels::ref::round_to_half(v) : v;
}

// Strictly positive float scales, scalar or one per channel.
const Tensor* positive_scale(const Graph& graph, const Node& node) {
  const Tensor* scale = find_initializer(graph, node.inputs[1]);
  if (scale == nullptr || scale->dims.size() > 1 || scale->floats.empty() ||
      !std::ranges::all_of(scale->floats, [](float v) { return v > 0.0F; })) {
    return nullptr;
  }
  return scale->data_type == kFloat || scale->data_type == kFloat16 ? scale : nullptr;
}

// Quantization axis (1 by default, ONNX); nullopt if block_size or an axis out of rank.
std::optional<std::int64_t> quant_axis(const Node& node) {
  std::int64_t axis = 1;
  for (const Attribute& a : node.attributes) {
    if (a.name == "block_size" && a.i != 0) return std::nullopt;
    if (a.name == "axis") axis = a.i;
  }
  return axis;
}

// Constant weights quantized per channel: x_k rounded to the grid of its channel's scale. dequantize: x_k is
// already the q of an INT8 initializer (DequantizeLinear alone), returned as q × scale.
std::optional<Tensor> fold_per_channel(const Tensor& weights, const Tensor& scale, std::int64_t axis,
                                       std::string name, bool dequantize = false) {
  const auto rank = static_cast<std::int64_t>(weights.dims.size());
  if (axis < 0) axis += rank;
  if (axis < 0 || axis >= rank || weights.floats.empty() ||
      weights.dims[static_cast<std::size_t>(axis)] != static_cast<std::int64_t>(scale.floats.size()) ||
      (dequantize ? weights.data_type != kInt8
                  : (weights.data_type != kFloat && weights.data_type != kFloat16))) {
    return std::nullopt;
  }
  std::size_t inner = 1;
  for (std::int64_t d = axis + 1; d < rank; ++d)
    inner *= static_cast<std::size_t>(weights.dims[static_cast<std::size_t>(d)]);
  Tensor out = weights;
  out.name = std::move(name);
  if (dequantize) out.data_type = scale.data_type;
  for (std::size_t k = 0; k < out.floats.size(); ++k) {
    const float s = scale.floats[(k / inner) % scale.floats.size()];
    // On the grid, in the weights' type: a float16 initializer stays representable in binary16.
    out.floats[k] = dequantize ? dequantized(out.floats[k], s, scale.data_type)
                               : dequantized(on_grid(out.floats[k], s), 1.0F, out.data_type);
  }
  return out;
}

// The INT8 DequantizeLinear that alone reads the QuantizeLinear's output. Without a zero point (two inputs),
// its own is 0 in the type of its input, the QuantizeLinear's.
bool pairs_with(const Graph& graph, const Node& quant, const Node& dequant) {
  return is_default_domain(dequant.domain) && dequant.op_type == "DequantizeLinear" &&
         dequant.outputs.size() == 1 && (dequant.inputs.size() == 2 || dequant.inputs.size() == 3) &&
         dequant.inputs[0] == quant.outputs[0] && (dequant.inputs.size() == 2 || int8_zero(graph, dequant));
}

// A lone DequantizeLinear of an INT8 initializer (weights stored as integers by the quantization tool): the
// float initializer q × scale, in the scale's type, scalar or per channel; nullopt otherwise. Without a zero
// point (two inputs), an INT8's is 0.
std::optional<Tensor> fold_dequantized(const Graph& graph, const Node& dequant) {
  if (!is_default_domain(dequant.domain) || dequant.op_type != "DequantizeLinear" ||
      dequant.outputs.size() != 1 || (dequant.inputs.size() != 2 && !int8_zero(graph, dequant)))
    return std::nullopt;
  const Tensor* weights = find_initializer(graph, dequant.inputs[0]);
  const Tensor* scale = positive_scale(graph, dequant);
  const auto axis = quant_axis(dequant);
  if (weights == nullptr || weights->data_type != kInt8 || scale == nullptr || !axis) return std::nullopt;
  // A scale of one element (some exporters write [1] for a scalar) is a scalar, as in the pair fusion.
  if (scale->floats.size() == 1) {
    Tensor out = *weights;
    out.name = dequant.outputs[0];
    out.data_type = scale->data_type;
    for (float& v : out.floats) v = dequantized(v, scale->floats[0], scale->data_type);
    return out;
  }
  return fold_per_channel(*weights, *scale, *axis, dequant.outputs[0], true);
}

// The lone INT8 DequantizeLinear nodes, on integer weights, folded into initializers (added to folded); their
// count.
std::size_t fold_lone_dequantized(const Graph& graph, std::vector<bool>& removed,
                                  std::vector<Tensor>& folded) {
  std::size_t fused = 0;
  for (std::size_t d = 0; d < graph.nodes.size(); ++d) {
    if (removed[d]) continue;
    auto weights = fold_dequantized(graph, graph.nodes[d]);
    if (!weights) continue;
    folded.push_back(std::move(*weights));
    removed[d] = true;
    ++fused;
  }
  return fused;
}

// The removed nodes, the added folded initializers; then the INT8 zero points and weights that no node reads
// anymore.
void apply_fusion(Graph& graph, const std::vector<bool>& removed, std::vector<Tensor>& folded) {
  std::size_t kept = 0;
  for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
    if (removed[n]) continue;
    if (kept != n) graph.nodes[kept] = std::move(graph.nodes[n]);
    ++kept;
  }
  graph.nodes.resize(kept);
  for (Tensor& t : folded) graph.initializers.push_back(std::move(t));
  std::unordered_set<std::string> still_read;
  for (const Node& node : graph.nodes) still_read.insert(node.inputs.begin(), node.inputs.end());
  std::erase_if(graph.initializers,
                [&](const Tensor& t) { return t.data_type == kInt8 && !still_read.contains(t.name); });
}

}  // namespace

std::size_t fuse_int8_quant_pairs(Graph& graph) {
  std::unordered_map<std::string, std::vector<std::size_t>> readers;
  for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
    for (const std::string& name : graph.nodes[n].inputs) readers[name].push_back(n);
  }
  const std::unordered_set<std::string> graph_outputs = [&] {
    std::unordered_set<std::string> names;
    for (const ValueInfo& info : graph.outputs) names.insert(info.name);
    return names;
  }();

  std::vector<bool> removed(graph.nodes.size(), false);
  std::vector<Tensor> folded;
  std::size_t fused = 0;
  for (std::size_t q = 0; q < graph.nodes.size(); ++q) {
    Node& quant = graph.nodes[q];
    if (!is_default_domain(quant.domain) || quant.op_type != "QuantizeLinear" || quant.outputs.size() != 1)
      continue;
    if (!int8_zero(graph, quant)) continue;
    const auto users = readers.find(quant.outputs[0]);
    if (users == readers.end() || users->second.size() != 1 || graph_outputs.contains(quant.outputs[0]))
      continue;
    const std::size_t d = users->second[0];
    Node& dequant = graph.nodes[d];
    if (!pairs_with(graph, quant, dequant)) continue;
    const Tensor* qs = positive_scale(graph, quant);
    const Tensor* ds = positive_scale(graph, dequant);
    const auto q_axis = quant_axis(quant);
    const auto d_axis = quant_axis(dequant);
    // The DequantizeLinear's scale sets the output type: a pair with two scale types is not fused.
    if (qs == nullptr || ds == nullptr || !q_axis || !d_axis || qs->floats != ds->floats ||
        qs->data_type != ds->data_type)
      continue;

    // A scale of one element (some exporters write [1] for a scalar) is a scalar.
    if (qs->floats.size() == 1) {
      Node fake{.name = dequant.name.empty() ? quant.name : dequant.name,
                .op_type = "FakeQuantInt8",
                .domain = std::string(kInternalDomain),
                .inputs = {quant.inputs[0], quant.inputs[1]},
                .outputs = {dequant.outputs[0]}};
      quant = std::move(fake);
      removed[d] = true;
    } else {
      // Per channel: only constant weights fold, into a rounded initializer.
      const Tensor* weights = find_initializer(graph, quant.inputs[0]);
      if (weights == nullptr || *q_axis != *d_axis) continue;
      auto rounded = fold_per_channel(*weights, *qs, *q_axis, dequant.outputs[0]);
      if (!rounded) continue;
      folded.push_back(std::move(*rounded));
      removed[q] = true;
      removed[d] = true;
    }
    ++fused;
  }
  fused += fold_lone_dequantized(graph, removed, folded);
  if (fused == 0) return 0;
  apply_fusion(graph, removed, folded);
  return fused;
}

}  // namespace kirari::lower::onnx
