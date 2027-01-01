// Constant folding, nodes and constants that repeat, dead-code elimination and removal of no-op nodes.
#include <algorithm>
#include <cstdint>
#include <iterator>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "lower/constant_pool.h"
#include "lower/graph.h"
#include "lower/ops.h"
#include "lower/passes.h"

namespace kirari::lower {
namespace {

// Beyond this, folding would cost more memory than computing at run time.
constexpr std::size_t kMaxFoldedElements = std::size_t{1} << 22;

// Bytes of a node's outputs once folded.
std::uint64_t folded_bytes(const Graph& graph, const Node& node) {
  std::uint64_t bytes = 0;
  for (const TensorId id : node.outputs) {
    const Tensor& t = graph.tensors[id];
    const std::uint64_t width = t.type == DataType::I64 ? sizeof(std::int64_t)
                              : t.type == DataType::I8 ? sizeof(std::int8_t)
                                                       : sizeof(float);
    bytes += element_count(t.dims) * width;
  }
  return bytes;
}

// Work of the operations whose folding costs more than their output: output × largest input. Zero for others.
std::uint64_t folded_work(const Graph& graph, const Node& node) {
  switch (node.op) {
    case OpKind::Conv:
    case OpKind::ConvTranspose:
    case OpKind::AveragePool:
    case OpKind::GridSample:
    case OpKind::MatMul:  // output × k, bounded above by output × the largest input
      break;
    default:
      return 0;
  }
  std::uint64_t out = 0;
  for (const TensorId id : node.outputs) out += element_count(graph.tensors[id].dims);
  std::uint64_t in = 1;
  for (const TensorId id : node.inputs) {
    if (id != kNoTensor) in = std::max<std::uint64_t>(in, element_count(graph.tensors[id].dims));
  }
  return out * in;
}

bool constant(const Graph& graph, TensorId id) {
  return id == kNoTensor || graph.tensors[id].kind == TensorKind::Constant;
}

bool has_input(const Node& node, std::size_t index) {
  return index < node.inputs.size() && node.inputs[index] != kNoTensor;
}

// Optional input absent, or a constant whose every element satisfies pred.
template <class Pred>
bool absent_or_all(const Graph& graph, const Node& node, std::size_t index, Pred pred) {
  if (!has_input(node, index)) return true;
  const Value* value = constant_operand(graph, node, index);
  if (value == nullptr) return false;
  return (value->type == DataType::I64 || value->type == DataType::I8)
             ? std::ranges::all_of(value->i, pred)
             : std::ranges::all_of(value->f, pred);
}

// Values all 0 or 1: a constant that has only those, or the output of a comparison or of a logic operator,
// possibly carried. producer: the node that writes each tensor (producers).
bool boolean_values(const Graph& graph, std::span<const std::size_t> producer, TensorId id) {
  while (id != kNoTensor) {
    const Tensor& t = graph.tensors[id];
    if (t.kind == TensorKind::Constant) {
      return t.value.type == DataType::I64 &&
             std::ranges::all_of(t.value.i, [](auto v) { return v == 0 || v == 1; });
    }
    if (producer[id] == kNoNode || graph.nodes[producer[id]].inputs.empty()) return false;
    const Node& node = graph.nodes[producer[id]];
    switch (node.op) {
      case OpKind::Equal:
      case OpKind::Less:
      case OpKind::Greater:
      case OpKind::GreaterOrEqual:
      case OpKind::Not:
      case OpKind::And:
        return true;
      case OpKind::Cast:
        if (const auto* cast = std::get_if<CastAttrs>(&node.attrs); cast != nullptr && cast->boolean)
          return true;
        if (t.type != DataType::I64 || graph.tensors[node.inputs[0]].type != DataType::I64) return false;
        break;
      case OpKind::Identity:
      case OpKind::Reshape:
      case OpKind::Squeeze:
      case OpKind::Unsqueeze:
      case OpKind::Expand:
      case OpKind::Tile:
        break;
      default:
        return false;
    }
    id = node.inputs[0];
  }
  return false;
}

bool identity_perm(const Node& node) {
  const auto* attrs = std::get_if<TransposeAttrs>(&node.attrs);
  if (attrs == nullptr) return false;
  for (std::size_t k = 0; k < attrs->perm.size(); ++k) {
    if (attrs->perm[k] != static_cast<std::int64_t>(k)) return false;
  }
  return !attrs->perm.empty();
}

// Does a Cast to its input's own type keep every value? The interpreter computes in FP32: a Cast to F16
// rounds, it is not neutral. A Cast to bool only keeps values that are already 0 or 1.
bool cast_keeps(const Graph& graph, std::span<const std::size_t> producer, const Node& node) {
  if (const auto* cast = std::get_if<CastAttrs>(&node.attrs); cast != nullptr && cast->boolean)
    return boolean_values(graph, producer, node.inputs[0]);
  return graph.tensors[node.inputs[0]].type != DataType::F16;
}

// Does the node copy its first input to its output, unchanged?
bool is_noop(const Graph& graph, std::span<const std::size_t> producer, const Node& node) {
  if (node.inputs.empty() || node.outputs.size() != 1 || node.inputs[0] == kNoTensor) return false;
  const Tensor& in = graph.tensors[node.inputs[0]];
  const Tensor& out = graph.tensors[node.outputs[0]];
  if (!in.known || !out.known || in.type != out.type) return false;
  const bool same_dims = in.dims == out.dims;
  switch (node.op) {
    case OpKind::Identity:
      return true;
    case OpKind::Cast:  // equal types checked above
      return cast_keeps(graph, producer, node);
    case OpKind::Reshape:
    case OpKind::Unsqueeze:
    case OpKind::Squeeze:
    case OpKind::Expand:
    case OpKind::Tile:
      return same_dims;
    case OpKind::Transpose:
      return identity_perm(node) || in.dims.size() <= 1;
    case OpKind::Concat:
      return node.inputs.size() == 1;
    case OpKind::Split:
      return same_dims;
    case OpKind::Slice:  // same shape and step of 1: everything is kept, in order
      return same_dims && absent_or_all(graph, node, 4, [](auto v) { return v == 1; });
    case OpKind::Pad:
      return same_dims && has_input(node, 1) && absent_or_all(graph, node, 1, [](auto v) { return v == 0; });
    case OpKind::Resize:  // equal sizes, or scales exactly 1
      return same_dims && absent_or_all(graph, node, 2, [](auto v) { return v == 1; });
    default:
      return false;
  }
}

// A ConstantOfShape too large to fold (full-size TemporalFix) becomes the Expand of its value alone to its
// shape: backends can broadcast, not fill.
void fill_as_expand(Graph& graph, Node& node) {
  const Tensor& out = graph.tensors[node.outputs[0]];
  if (!out.known) return;
  const auto* fill = std::get_if<FillAttrs>(&node.attrs);
  const FillAttrs value = fill != nullptr ? *fill : FillAttrs{};
  Tensor one{.name = out.name + "_fill", .kind = TensorKind::Constant, .type = value.type, .known = true};
  one.dims = Dims(out.dims.size(), 1);
  one.value = Value{.type = value.type, .dims = one.dims};
  if (value.type == DataType::I64)
    one.value.i = {value.i};
  else
    one.value.f = {value.f};
  while (find_tensor(graph, one.name)) one.name += '_';
  const TensorId shape = node.inputs[0];
  const TensorId id = add_tensor(graph, std::move(one));
  node.op = OpKind::Expand;
  node.inputs = {id, shape};
  node.attrs = {};
}

// Tensors that stand for others, applied to the inputs of the nodes as they are visited.
class Substitution {
 public:
  explicit Substitution(std::size_t tensors) : stands_(tensors) {
    std::iota(stands_.begin(), stands_.end(), TensorId{0});
  }
  // to, then whatever replaces it later, stands for from.
  void replace(TensorId from, TensorId to) { stands_[from] = to; }
  void apply(std::vector<TensorId>& ids) {
    for (TensorId& id : ids) {
      if (id != kNoTensor) id = resolve(id);
    }
  }

 private:
  TensorId resolve(TensorId id) {
    TensorId last = id;
    while (stands_[last] != last) last = stands_[last];
    // The path shortened: the next lookup is direct.
    while (stands_[id] != last) id = std::exchange(stands_[id], last);
    return last;
  }
  std::vector<TensorId> stands_;
};

// Nodes that depend on no graph input, kept once each: GMFlow writes the same window mask for every one of
// its attention layers (Expand, Cast, Tile), too large for folding on a large frame. Their equal constants
// are one tensor, so that two chains written apart are recognized from their first node on.
class RepeatedNodes {
 public:
  explicit RepeatedNodes(const Graph& graph)
      : graph_(&graph), pool_(graph), uses_(graph.tensors.size()), fixed_(graph.tensors.size(), false) {}

  // To call on each node in order: rewires its inputs. True if an earlier node computes the same thing: its
  // outputs stand for this node's.
  bool absorb(Node& node) {
    uses_.apply(node.inputs);
    // A folded output is a constant by now.
    if (!std::ranges::all_of(node.inputs, [&](TensorId id) { return constant(*graph_, id) || fixed_[id]; }))
      return false;
    for (TensorId& id : node.inputs) id = pool_.canonical(id);
    for (const TensorId id : node.outputs) fixed_[id] = true;
    const std::optional<std::uint64_t> attrs = attrs_key(node.attrs);
    if (!attrs ||
        std::ranges::any_of(node.outputs, [&](TensorId id) { return is_graph_output(*graph_, id); }))
      return false;
    std::vector<std::uint64_t> key{static_cast<std::uint64_t>(node.op), *attrs, node.outputs.size()};
    key.insert(key.end(), node.inputs.begin(), node.inputs.end());
    const auto [met, first] = met_.try_emplace(std::move(key), node.outputs);
    if (first) return false;
    for (std::size_t k = 0; k < node.outputs.size(); ++k) uses_.replace(node.outputs[k], met->second[k]);
    return true;
  }

 private:
  // The operations that repeat in the networks of the player have no attributes, or a Cast's.
  static std::optional<std::uint64_t> attrs_key(const Attrs& attrs) {
    if (std::holds_alternative<NoAttrs>(attrs)) return 0;
    const auto* cast = std::get_if<CastAttrs>(&attrs);
    if (cast == nullptr) return std::nullopt;
    return 1 + (static_cast<std::uint64_t>(cast->to) * 2) + (cast->boolean ? 1 : 0);
  }

  const Graph* graph_;
  ConstantPool pool_;
  Substitution uses_;
  std::vector<bool> fixed_;                                          // same value at every run
  std::map<std::vector<std::uint64_t>, std::vector<TensorId>> met_;  // a node's key, its outputs
};

// Removes the marked nodes; returns their number.
int remove_marked(Graph& graph, const std::vector<bool>& gone) {
  std::size_t kept = 0;
  for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
    if (gone[n]) continue;
    if (kept != n) graph.nodes[kept] = std::move(graph.nodes[n]);
    ++kept;
  }
  const auto removed = static_cast<int>(graph.nodes.size() - kept);
  graph.nodes.resize(kept);
  return removed;
}

}  // namespace

std::expected<int, Refusal> fold_constants(Graph& graph, std::uint64_t budget, std::uint64_t work) {
  int folded = 0;
  RepeatedNodes repeated(graph);
  std::vector<Node> kept;
  for (Node& node : graph.nodes) {
    if (repeated.absorb(node)) {
      ++folded;
      continue;
    }
    const bool shape_of_known = node.op == OpKind::Shape && !node.inputs.empty() &&
                                node.inputs[0] != kNoTensor && graph.tensors[node.inputs[0]].known;
    const bool inputs_constant =
        std::ranges::all_of(node.inputs, [&](TensorId id) { return constant(graph, id); });
    const bool small = std::ranges::all_of(node.outputs, [&](TensorId id) {
      const Tensor& t = graph.tensors[id];
      return t.known && element_count(t.dims) <= kMaxFoldedElements;
    });
    if (!(shape_of_known || inputs_constant) || !small || folded_work(graph, node) > work ||
        folded_bytes(graph, node) > budget) {
      if (node.op == OpKind::ConstantOfShape && inputs_constant) fill_as_expand(graph, node);
      kept.push_back(std::move(node));
      continue;
    }
    budget -= folded_bytes(graph, node);
    work -= folded_work(graph, node);
    // Shape only reads the shape: a value without data is enough.
    Value probe;
    std::vector<const Value*> args;
    if (node.op == OpKind::Shape) {
      const Tensor& in = graph.tensors[node.inputs[0]];
      probe = Value{.type = in.type, .dims = in.dims};
      args.push_back(&probe);
    } else {
      for (const TensorId id : node.inputs)
        args.push_back(id == kNoTensor ? nullptr : &graph.tensors[id].value);
    }
    auto results = evaluate(node, args);
    if (!results) return std::unexpected(results.error());
    for (std::size_t k = 0; k < node.outputs.size(); ++k) {
      Tensor& out = graph.tensors[node.outputs[k]];
      out.kind = TensorKind::Constant;
      out.type = (*results)[k].type;
      out.dims = (*results)[k].dims;
      out.known = true;
      out.value = std::move((*results)[k]);
    }
    ++folded;
  }
  graph.nodes = std::move(kept);
  return folded;
}

int eliminate_dead_code(Graph& graph) {
  std::vector<bool> live(graph.tensors.size(), false);
  for (const TensorId id : graph.outputs) live[id] = true;
  std::vector<bool> gone(graph.nodes.size(), false);
  for (std::size_t n = graph.nodes.size(); n-- > 0;) {
    const Node& node = graph.nodes[n];
    gone[n] = std::ranges::none_of(node.outputs, [&](TensorId id) { return live[id]; });
    if (gone[n]) continue;
    for (const TensorId id : node.inputs) {
      if (id != kNoTensor) live[id] = true;
    }
  }
  const int removed = remove_marked(graph, gone);
  compact(graph);
  return removed;
}

int eliminate_identities(Graph& graph) {
  // Marked along the way and removed at once at the end: a long chain of no-op nodes stays linear.
  std::vector<std::size_t> producer = producers(graph);
  Substitution uses(graph.tensors.size());
  std::vector<bool> gone(graph.nodes.size(), false);
  for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
    Node& node = graph.nodes[n];
    uses.apply(node.inputs);
    if (!is_noop(graph, producer, node)) continue;
    const TensorId in = node.inputs[0];
    const TensorId out = node.outputs[0];
    if (!is_graph_output(graph, out)) {
      uses.replace(out, in);
    } else {
      // The graph output keeps its name: its producer writes it directly.
      const std::size_t maker = producer[in];
      if (maker == kNoNode || is_graph_output(graph, in)) continue;
      std::ranges::replace(graph.nodes[maker].outputs, in, out);
      producer[out] = maker;
      uses.replace(in, out);
    }
    gone[n] = true;
  }
  // A tensor renamed after its first readers.
  for (Node& node : graph.nodes) uses.apply(node.inputs);
  return remove_marked(graph, gone);
}

int merge_constants(Graph& graph) {
  ConstantPool pool(graph);
  std::vector<bool> merged(graph.tensors.size(), false);
  for (Node& node : graph.nodes) {
    for (TensorId& id : node.inputs) {
      const TensorId kept = pool.canonical(id);
      if (kept != id) merged[id] = true;
      id = kept;
    }
  }
  if (std::ranges::none_of(merged, [](bool m) { return m; })) return 0;
  compact(graph);
  return static_cast<int>(std::ranges::count(merged, true));
}

int constant_nodes_first(Graph& graph) {
  std::vector<bool> fixed(graph.tensors.size(), false);
  for (std::size_t id = 0; id < fixed.size(); ++id)
    fixed[id] = graph.tensors[id].kind == TensorKind::Constant;
  std::vector<Node> first;
  std::vector<Node> rest;
  for (Node& node : graph.nodes) {
    const bool constant_node =
        std::ranges::all_of(node.inputs, [&](TensorId id) { return id == kNoTensor || fixed[id]; }) &&
        std::ranges::none_of(node.outputs, [&](TensorId id) { return is_graph_output(graph, id); });
    if (constant_node) {
      for (const TensorId id : node.outputs) fixed[id] = true;
    }
    (constant_node ? first : rest).push_back(std::move(node));
  }
  const auto count = static_cast<int>(first.size());
  std::ranges::move(rest, std::back_inserter(first));
  graph.nodes = std::move(first);
  return count;
}

}  // namespace kirari::lower
