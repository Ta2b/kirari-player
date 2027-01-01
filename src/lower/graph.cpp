#include "lower/graph.h"

#include <algorithm>
#include <format>
#include <utility>

namespace kirari::lower {

std::string_view name(DataType type) {
  switch (type) {
    case DataType::F32:
      return "F32";
    case DataType::F16:
      return "F16";
    case DataType::I64:
      return "I64";
    case DataType::I8:
      return "I8";
  }
  return "?";
}

std::size_t element_size(DataType type) {
  switch (type) {
    case DataType::I8:
      return 1;
    case DataType::F16:
      return 2;
    case DataType::F32:
      return 4;
    case DataType::I64:
      return 8;
  }
  return 0;
}

std::size_t element_count(const Dims& dims) {
  std::size_t count = 1;
  for (const std::int64_t dim : dims) count *= static_cast<std::size_t>(dim);
  return count;
}

std::string format_dims(const Dims& dims) {
  std::string out = "[";
  for (std::size_t i = 0; i < dims.size(); ++i) {
    if (i != 0) out += ',';
    out += dims[i] < 0 ? std::string{"?"} : std::to_string(dims[i]);
  }
  return out + "]";
}

Value make_value(DataType type, Dims dims) {
  Value value{.type = type, .dims = std::move(dims)};
  const std::size_t count = element_count(value.dims);
  if (type == DataType::I64 || type == DataType::I8) {
    value.i.assign(count, 0);
  } else {
    value.f.assign(count, 0.0F);
  }
  return value;
}

std::size_t value_size(const Value& value) {
  return (value.type == DataType::I64 || value.type == DataType::I8) ? value.i.size() : value.f.size();
}

std::int64_t align_up(std::int64_t value, std::int64_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

std::uint64_t storage_bytes(const Tensor& tensor) {
  if (!tensor.known) return 0;
  std::uint64_t count = element_count(tensor.dims);
  if (tensor.layout == Layout::Nhwc16 && tensor.dims.size() == 4 && tensor.dims[1] > 0) {
    const auto channels = static_cast<std::uint64_t>(tensor.dims[1]);
    count = count / channels * static_cast<std::uint64_t>(align_up(tensor.dims[1], 16));
  }
  return count * element_size(tensor.type);
}

TensorId add_tensor(Graph& graph, Tensor tensor) {
  graph.tensors.push_back(std::move(tensor));
  return static_cast<TensorId>(graph.tensors.size() - 1);
}

std::optional<TensorId> find_tensor(const Graph& graph, std::string_view name) {
  for (std::size_t i = 0; i < graph.tensors.size(); ++i) {
    if (graph.tensors[i].name == name) return static_cast<TensorId>(i);
  }
  return std::nullopt;
}

bool is_graph_output(const Graph& graph, TensorId id) {
  return std::ranges::find(graph.outputs, id) != graph.outputs.end();
}

bool is_graph_input(const Graph& graph, TensorId id) {
  return std::ranges::find(graph.inputs, id) != graph.inputs.end();
}

std::vector<std::vector<std::size_t>> consumers(const Graph& graph) {
  std::vector<std::vector<std::size_t>> out(graph.tensors.size());
  for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
    for (const TensorId id : graph.nodes[n].inputs) {
      if (id == kNoTensor) continue;
      auto& list = out[id];
      if (list.empty() || list.back() != n) list.push_back(n);
    }
  }
  return out;
}

std::vector<std::size_t> producers(const Graph& graph) {
  std::vector<std::size_t> out(graph.tensors.size(), kNoNode);
  for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
    for (const TensorId id : graph.nodes[n].outputs) out[id] = n;
  }
  return out;
}

std::size_t constant_prefix(const Graph& graph) {
  std::vector<bool> fixed(graph.tensors.size(), false);
  for (std::size_t id = 0; id < fixed.size(); ++id)
    fixed[id] = graph.tensors[id].kind == TensorKind::Constant;
  std::size_t count = 0;
  for (const Node& node : graph.nodes) {
    const bool reads_fixed =
        std::ranges::all_of(node.inputs, [&](TensorId id) { return id == kNoTensor || fixed[id]; });
    if (!reads_fixed ||
        std::ranges::any_of(node.outputs, [&](TensorId id) { return is_graph_output(graph, id); }))
      break;
    for (const TensorId id : node.outputs) fixed[id] = true;
    ++count;
  }
  return count;
}

TensorId add_constant(Graph& graph, const std::string& base, Value value) {
  std::string name = base;
  while (find_tensor(graph, name)) name += '_';
  Tensor tensor{.name = std::move(name),
                .kind = TensorKind::Constant,
                .type = value.type,
                .dims = value.dims,
                .known = true,
                .value = std::move(value)};
  return add_tensor(graph, std::move(tensor));
}

const Value* constant_operand(const Graph& graph, const Node& node, std::size_t index) {
  if (index >= node.inputs.size() || node.inputs[index] == kNoTensor) return nullptr;
  const Tensor& tensor = graph.tensors[node.inputs[index]];
  return tensor.kind == TensorKind::Constant ? &tensor.value : nullptr;
}

void GraphIndex::refresh() {
  if (fresh_) return;
  // Two passes over the nodes, in flat arrays: a fusion rebuilds the whole index, without one allocation per
  // tensor.
  const std::size_t tensors = graph_->tensors.size();
  producers_.assign(tensors, kNoNode);
  offsets_.assign(tensors + 1, 0);
  for (std::size_t n = 0; n < graph_->nodes.size(); ++n) {
    const Node& node = graph_->nodes[n];
    for (const TensorId id : node.outputs) producers_[id] = n;
    for (std::size_t k = 0; k < node.inputs.size(); ++k) {
      const TensorId id = node.inputs[k];
      // A node that reads the same tensor twice counts once (like consumers()).
      if (id != kNoTensor &&
          std::ranges::find(node.inputs.begin(), node.inputs.begin() + static_cast<std::ptrdiff_t>(k), id) ==
              node.inputs.begin() + static_cast<std::ptrdiff_t>(k))
        ++offsets_[id + 1];
    }
  }
  for (std::size_t t = 0; t < tensors; ++t) offsets_[t + 1] += offsets_[t];
  readers_.assign(offsets_[tensors], 0);
  std::vector<std::size_t> fill(offsets_.begin(), offsets_.end() - 1);
  for (std::size_t n = 0; n < graph_->nodes.size(); ++n) {
    const Node& node = graph_->nodes[n];
    for (std::size_t k = 0; k < node.inputs.size(); ++k) {
      const TensorId id = node.inputs[k];
      if (id != kNoTensor &&
          std::ranges::find(node.inputs.begin(), node.inputs.begin() + static_cast<std::ptrdiff_t>(k), id) ==
              node.inputs.begin() + static_cast<std::ptrdiff_t>(k))
        readers_[fill[id]++] = n;
    }
  }
  fresh_ = true;
}

std::size_t GraphIndex::producer(TensorId id) {
  refresh();
  return producers_[id];
}

std::span<const std::size_t> GraphIndex::readers(TensorId id) {
  refresh();
  return std::span<const std::size_t>(readers_).subspan(offsets_[id], offsets_[id + 1] - offsets_[id]);
}

std::optional<std::size_t> GraphIndex::sole_reader(TensorId id) {
  if (is_graph_output(*graph_, id)) return std::nullopt;
  const std::span<const std::size_t> list = readers(id);
  if (list.size() != 1) return std::nullopt;
  if (std::ranges::count(graph_->nodes[list[0]].inputs, id) != 1) return std::nullopt;
  return list[0];
}

void replace_uses(Graph& graph, TensorId from, TensorId to) {
  for (Node& node : graph.nodes) std::ranges::replace(node.inputs, from, to);
}

void compact(Graph& graph) {
  std::vector<bool> used(graph.tensors.size(), false);
  for (const Node& node : graph.nodes) {
    for (const TensorId id : node.inputs) {
      if (id != kNoTensor) used[id] = true;
    }
    for (const TensorId id : node.outputs) used[id] = true;
  }
  for (const TensorId id : graph.inputs) used[id] = true;
  for (const TensorId id : graph.outputs) used[id] = true;

  std::vector<TensorId> remap(graph.tensors.size(), kNoTensor);
  std::vector<Tensor> kept;
  for (std::size_t i = 0; i < graph.tensors.size(); ++i) {
    if (!used[i]) continue;
    remap[i] = static_cast<TensorId>(kept.size());
    kept.push_back(std::move(graph.tensors[i]));
  }
  auto renumber = [&](std::vector<TensorId>& ids) {
    for (TensorId& id : ids) {
      if (id != kNoTensor) id = remap[id];
    }
  };
  for (Node& node : graph.nodes) {
    renumber(node.inputs);
    renumber(node.outputs);
  }
  renumber(graph.inputs);
  renumber(graph.outputs);
  graph.tensors = std::move(kept);
}

bool bounded_dims(const Dims& dims) {
  if (dims.size() > kMaxRank) return false;
  std::uint64_t count = 1;
  for (const std::int64_t dim : dims) {
    if (dim < 0 || dim > kMaxDim) return false;
    count *= static_cast<std::uint64_t>(dim);  // at most 2^32 · 2^24: no overflow
    if (count > kMaxElements) return false;
  }
  return true;
}

namespace {

// A constant carries a complete value, of the declared type and shape.
bool coherent_constant(const Tensor& tensor) {
  const Value& value = tensor.value;
  if (!tensor.known || value.type != tensor.type || value.dims != tensor.dims || !bounded_dims(tensor.dims))
    return false;
  const bool integer = value.type == DataType::I64 || value.type == DataType::I8;
  return value_size(value) == element_count(value.dims) && (integer ? value.f.empty() : value.i.empty());
}

}  // namespace

std::expected<void, Refusal> validate(const Graph& graph) {
  auto invalid = [](std::string detail) {
    return std::unexpected(Refusal{RefusalCode::GraphInvalid, std::move(detail)});
  };
  const std::size_t count = graph.tensors.size();
  // A tensor is available if it is an input, a constant, or written above.
  std::vector<bool> ready(count, false);
  for (std::size_t i = 0; i < count; ++i) ready[i] = graph.tensors[i].kind != TensorKind::Activation;
  for (const TensorId id : graph.inputs) {
    if (id >= count || graph.tensors[id].kind != TensorKind::Input) return invalid("invalid graph input");
  }
  for (std::size_t i = 0; i < count; ++i) {
    const Tensor& tensor = graph.tensors[i];
    if (tensor.kind == TensorKind::Constant && !coherent_constant(tensor))
      return invalid(std::format("constant {} inconsistent with its value", tensor.name));
    if (tensor.kind == TensorKind::Input && !is_graph_input(graph, static_cast<TensorId>(i)))
      return invalid(std::format("{}: input outside the graph interface", tensor.name));
  }
  for (const Node& node : graph.nodes) {
    for (const TensorId id : node.inputs) {
      if (id == kNoTensor) continue;
      if (id >= count) return invalid(std::format("{}: input outside the graph", node.name));
      if (!ready[id])
        return invalid(std::format("{}: {} read before being written", node.name, graph.tensors[id].name));
    }
    for (const TensorId id : node.outputs) {
      if (id >= count) return invalid(std::format("{}: output outside the graph", node.name));
      if (ready[id]) return invalid(std::format("{}: {} written twice", node.name, graph.tensors[id].name));
      ready[id] = true;
    }
  }
  for (const TensorId id : graph.outputs) {
    if (id >= count || !ready[id]) return invalid("graph output never written");
  }
  return {};
}

}  // namespace kirari::lower
