#include "lower/import.h"

#include <algorithm>
#include <format>
#include <fstream>
#include <limits>
#include <new>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/utf8_path.h"
#include "lower/graph.h"
#include "lower/import_attrs.h"
#include "lower/onnx_int8.h"
#include "lower/ops.h"
#include "lower/protobuf.h"

namespace kirari::lower {
namespace {

std::unexpected<Refusal> invalid(std::string detail) {
  return std::unexpected(Refusal{RefusalCode::GraphInvalid, std::move(detail)});
}

using onnx::is_default_domain;
using proto::unsupported;

std::expected<std::int64_t, Refusal> default_opset(const onnx::Model& model) {
  std::optional<std::int64_t> version;
  for (const onnx::OpsetId& opset : model.opsets) {
    if (is_default_domain(opset.domain)) version = opset.version;
  }
  if (!version) return unsupported("opset of the default ONNX domain missing");
  if (*version < kMinOpset || *version > kMaxOpset) {
    return unsupported(std::format("opset {}: only {} to {} are supported", *version, kMinOpset, kMaxOpset));
  }
  return *version;
}

std::string node_label(const onnx::Node& node, std::size_t index) {
  return node.name.empty() ? std::format("{}#{}", node.op_type, index) : node.name;
}

class Builder {
 public:
  std::expected<TensorId, Refusal> declare(Tensor tensor) {
    if (tensor.name.empty()) return invalid("tensor without a name");
    if (ids_.contains(tensor.name)) return invalid(std::format("{} declared twice", tensor.name));
    std::string key = tensor.name;
    const TensorId id = add_tensor(graph, std::move(tensor));
    ids_.emplace(std::move(key), id);
    return id;
  }

  std::expected<TensorId, Refusal> lookup(const std::string& name) const {
    const auto it = ids_.find(name);
    if (it == ids_.end()) return invalid(std::format("tensor {} never defined", name));
    return it->second;
  }

  bool contains(const std::string& name) const { return ids_.contains(name); }

  Graph graph;

 private:
  std::unordered_map<std::string, TensorId> ids_;
};

std::expected<TensorId, Refusal> declare_constant(Builder& b, std::string name,
                                                  std::expected<Value, Refusal> value) {
  if (!value) return std::unexpected(value.error());
  Tensor tensor{.name = std::move(name),
                .kind = TensorKind::Constant,
                .type = value->type,
                .dims = value->dims,
                .known = true,
                .value = std::move(*value)};
  return b.declare(std::move(tensor));
}

std::expected<void, Refusal> declare_input(Builder& b, const onnx::ValueInfo& info) {
  auto type = detail::data_type_of(info.elem_type, info.name);
  if (!type) return std::unexpected(type.error());
  if (info.dims.size() > kMaxRank) return invalid(std::format("{}: rank {}", info.name, info.dims.size()));
  const bool known = info.has_shape && std::ranges::none_of(info.dims, [](std::int64_t d) { return d < 0; });
  Tensor tensor{
      .name = info.name, .kind = TensorKind::Input, .type = *type, .dims = info.dims, .known = known};
  auto id = b.declare(std::move(tensor));
  if (!id) return std::unexpected(id.error());
  b.graph.inputs.push_back(*id);
  return {};
}

std::expected<Node, Refusal> import_node(Builder& b, const onnx::Node& source, std::size_t index,
                                         std::int64_t opset) {
  const std::string label = node_label(source, index);
  const bool internal = source.domain == kInternalDomain;
  const std::optional<OpKind> op =
      internal || is_default_domain(source.domain) ? op_from_onnx(source.op_type, internal) : std::nullopt;
  if (!op && !is_default_domain(source.domain)) {
    return std::unexpected(
        Refusal{RefusalCode::OperatorUnknown, std::format("{}:{}", source.domain, source.op_type)});
  }
  if (!op) return std::unexpected(Refusal{RefusalCode::OperatorUnknown, source.op_type});
  if (source.inputs.size() > op_info(*op).onnx_max_inputs) {
    return invalid(std::format("{}: {} inputs for {}", label, source.inputs.size(), source.op_type));
  }

  auto attrs = detail::import_attrs(*op, source, opset);
  if (!attrs) return std::unexpected(attrs.error());
  Node node{.name = label, .op = *op, .attrs = std::move(attrs->attrs)};
  for (const std::string& name : source.inputs) {
    if (name.empty()) {
      node.inputs.push_back(kNoTensor);
      continue;
    }
    auto id = b.lookup(name);
    if (!id) return std::unexpected(id.error());
    node.inputs.push_back(*id);
  }
  if (attrs->input_from_attr) {
    if (node.inputs.size() > 1) return invalid(std::format("{}: attribute and input at once", label));
    if (node.inputs.empty()) return invalid(std::format("{}: data input missing", label));
    std::string name = std::format("{}/attribute", label);
    while (b.contains(name)) name += '_';
    auto id = declare_constant(b, name, std::move(*attrs->input_from_attr));
    if (!id) return std::unexpected(id.error());
    node.inputs.push_back(*id);
  }
  while (!node.inputs.empty() && node.inputs.back() == kNoTensor) node.inputs.pop_back();
  for (const std::string& name : source.outputs) {
    auto id = b.lookup(name);
    if (!id) return std::unexpected(id.error());
    node.outputs.push_back(*id);
  }
  return node;
}

// Stable topological sort: a node comes as soon as all its inputs exist. The order returned is that of
// repeated passes over the list (at each pass, in file order, the nodes whose inputs are ready), computed in
// one go: a node's pass is that of its producers, plus one when the producer comes after it in the file. The
// passes themselves cost the square of the node count on a file in reverse order (8.5 s for 40,000 nodes).
std::expected<std::vector<Node>, Refusal> sort_nodes(const Graph& graph, std::vector<Node> nodes) {
  std::vector<std::size_t> producer(graph.tensors.size(), kNoNode);
  for (std::size_t n = 0; n < nodes.size(); ++n) {
    for (const TensorId id : nodes[n].outputs) producer[id] = n;
  }
  // What a node waits for: its inputs that come out of a node. An activation without a producer never
  // arrives.
  const auto waits_on = [&](TensorId id) {
    return id != kNoTensor && graph.tensors[id].kind == TensorKind::Activation;
  };
  std::vector<std::size_t> waiting(nodes.size(), 0);
  std::vector<std::vector<std::size_t>> users(nodes.size());
  for (std::size_t n = 0; n < nodes.size(); ++n) {
    for (const TensorId id : nodes[n].inputs) {
      if (!waits_on(id)) continue;
      ++waiting[n];
      if (producer[id] != kNoNode) users[producer[id]].push_back(n);
    }
  }
  std::vector<std::size_t> open;
  for (std::size_t n = 0; n < nodes.size(); ++n) {
    if (waiting[n] == 0) open.push_back(n);
  }
  std::vector<std::size_t> pass(nodes.size(), 0);
  std::vector<std::size_t> order;
  order.reserve(nodes.size());
  while (!open.empty()) {
    const std::size_t n = open.back();
    open.pop_back();
    for (const TensorId id : nodes[n].inputs) {
      if (!waits_on(id)) continue;
      const std::size_t from = producer[id];
      pass[n] = std::max(pass[n], pass[from] + (from > n ? 1U : 0U));
    }
    order.push_back(n);
    for (const std::size_t user : users[n]) {
      if (--waiting[user] == 0) open.push_back(user);
    }
  }
  if (order.size() < nodes.size()) return invalid("the graph contains a cycle");
  std::ranges::sort(
      order, [&](std::size_t a, std::size_t b) { return pass[a] != pass[b] ? pass[a] < pass[b] : a < b; });
  std::vector<Node> sorted;
  sorted.reserve(nodes.size());
  for (const std::size_t n : order) sorted.push_back(std::move(nodes[n]));
  return sorted;
}

// QuantizeLinear or DequantizeLinear (a model with INT8 weights may only have DequantizeLinear).
bool quantize_op(std::string_view op_type) {
  return op_type == "QuantizeLinear" || op_type == "DequantizeLinear";
}

// Zero points and INT8 integers of Q/DQ: never graph constants.
bool quantized_storage(std::int32_t data_type) {
  return data_type == onnx::kInt8;
}

}  // namespace

std::expected<Graph, Refusal> import_model(const onnx::Model& model) {
  auto opset = default_opset(model);
  if (!opset) return std::unexpected(opset.error());
  // INT8 Q/DQ become FakeQuantInt8 on a copy of the graph, never on the original.
  onnx::Graph fused;
  const bool quantized =
      std::ranges::any_of(model.graph.nodes, [](const onnx::Node& n) { return quantize_op(n.op_type); });
  if (quantized) {
    fused = model.graph;
    onnx::fuse_int8_quant_pairs(fused);
  }
  const onnx::Graph& source = quantized ? fused : model.graph;
  Builder b;
  b.graph.opset = *opset;

  for (const onnx::Tensor& tensor : source.initializers) {
    // A zero point or integers left after the fusion belong to an unfused Q/DQ: the node is refused under its
    // operator name, more telling than the tensor type.
    if (quantized_storage(tensor.data_type)) continue;
    if (auto ok = declare_constant(b, tensor.name, detail::tensor_value(tensor)); !ok)
      return std::unexpected(ok.error());
  }
  for (const onnx::ValueInfo& info : source.inputs) {
    if (b.contains(info.name)) continue;  // IR < 4: the weights also appear among the inputs
    if (auto ok = declare_input(b, info); !ok) return std::unexpected(ok.error());
  }
  // Node outputs first, to accept a file whose order is not topological.
  for (std::size_t n = 0; n < source.nodes.size(); ++n) {
    const onnx::Node& node = source.nodes[n];
    if (node.op_type == "Constant" && is_default_domain(node.domain)) {
      if (node.outputs.size() != 1) return invalid(std::format("{}: one output", node_label(node, n)));
      if (auto ok = declare_constant(b, node.outputs[0], detail::constant_value(node)); !ok) {
        return std::unexpected(ok.error());
      }
      continue;
    }
    for (const std::string& name : node.outputs) {
      auto id = b.declare(Tensor{.name = name});
      if (!id) return std::unexpected(id.error());
    }
  }

  std::vector<Node> nodes;
  for (std::size_t n = 0; n < source.nodes.size(); ++n) {
    const onnx::Node& node = source.nodes[n];
    if (node.op_type == "Constant" && is_default_domain(node.domain)) continue;
    auto imported = import_node(b, node, n, *opset);
    if (!imported) return std::unexpected(imported.error());
    nodes.push_back(std::move(*imported));
  }
  auto sorted = sort_nodes(b.graph, std::move(nodes));
  if (!sorted) return std::unexpected(sorted.error());
  b.graph.nodes = std::move(*sorted);

  for (const onnx::ValueInfo& info : source.outputs) {
    auto id = b.lookup(info.name);
    if (!id) return std::unexpected(id.error());
    b.graph.outputs.push_back(*id);
  }
  if (b.graph.outputs.empty()) return invalid("graph without an output");
  if (auto ok = validate(b.graph); !ok) return std::unexpected(ok.error());
  return std::move(b.graph);
}

std::expected<Graph, Refusal> load_onnx(std::span<const std::byte> bytes) {
  // A hostile file that passes the decoder's caps without reaching them can still exhaust memory: a typed
  // refusal ("stage refused, the video continues"), not an exception that crosses the build.
  try {
    auto model = onnx::read_onnx(bytes);
    if (!model) return std::unexpected(model.error());
    return import_model(*model);
  } catch (const std::bad_alloc&) {
    return unsupported("not enough memory to read the model");
  }
}

std::expected<Graph, Refusal> load_onnx_file(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file)
    return std::unexpected(
        Refusal{RefusalCode::OnnxMalformed, std::format("{} unreadable", core::to_utf8(path))});
  const std::streamoff size = file.tellg();
  // A protobuf message does not exceed 2 GiB.
  if (size < 0 || size > std::streamoff{0x7FFFFFFF}) {
    return unsupported(std::format("{}: size outside [0, 2 GiB]", core::to_utf8(path)));
  }
  std::vector<std::byte> bytes;
  try {
    bytes.resize(static_cast<std::size_t>(size));
  } catch (const std::bad_alloc&) {
    return unsupported(std::format("{}: not enough memory to read it", core::to_utf8(path)));
  }
  file.seekg(0);
  file.read(reinterpret_cast<char*>(bytes.data()), size);
  if (!file)
    return std::unexpected(
        Refusal{RefusalCode::OnnxMalformed, std::format("{}: truncated read", core::to_utf8(path))});
  return load_onnx(bytes);
}

}  // namespace kirari::lower
