// Rank 4 at most for engines with NCHW tensors (Vulkan): TemporalFix stores its seven frames as 1 × 7 × C × H
// × W and takes the taps out of it with Gather. Two rewrites, without changing anything in the computation:
// - a Gather of known indices on an activation becomes Slices (one per run of consecutive indices), joined by
//   a Concat, or followed by a Reshape when the index is a scalar that removes the axis;
// - a rank-5 tensor whose first dimension is 1 loses this dimension, and the nodes that touch it are rewired
//   (axes shifted, Reshape and Expand shapes rewritten).
// The second works on a copy, checked by a new shape inference: a node it cannot rewire leaves the graph as
// is, and the engine then refuses rank 5 as before.
#include <algorithm>
#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "lower/graph.h"
#include "lower/passes.h"
#include "lower/shape.h"

namespace kirari::lower {
namespace {

TensorId add_ints(Graph& graph, const std::string& name, Dims values) {
  Tensor tensor{.name = name, .kind = TensorKind::Constant, .type = DataType::I64, .known = true};
  tensor.dims = {static_cast<std::int64_t>(values.size())};
  tensor.value = Value{.type = DataType::I64, .dims = tensor.dims, .i = std::move(values)};
  while (find_tensor(graph, tensor.name)) tensor.name += '_';
  return add_tensor(graph, std::move(tensor));
}

TensorId add_activation(Graph& graph, const std::string& name, DataType type, Dims dims) {
  Tensor tensor{
      .name = name, .kind = TensorKind::Activation, .type = type, .dims = std::move(dims), .known = true};
  while (find_tensor(graph, tensor.name)) tensor.name += '_';
  return add_tensor(graph, std::move(tensor));
}

std::optional<std::int64_t> normalized(std::int64_t axis, std::size_t rank) {
  const auto r = static_cast<std::int64_t>(rank);
  if (axis < -r || axis >= r) return std::nullopt;
  return axis < 0 ? axis + r : axis;
}

// --- Gather with known indices ---

// The nodes that replace Gather index; empty if it does not lend itself to it.
std::vector<Node> gather_slices(Graph& graph, const Node& node) {
  // Copied: add_activation and add_ints grow graph.tensors, a reference would not survive there.
  const Tensor& source = graph.tensors[node.inputs[0]];
  const Dims data_dims = source.dims;
  const DataType data_type = source.type;
  const Value* indices = constant_operand(graph, node, 1);
  if (source.kind == TensorKind::Constant || indices == nullptr || indices->type != DataType::I64 ||
      indices->dims.size() > 1 || indices->i.empty() || !source.known)
    return {};
  const auto* attrs = std::get_if<AxisAttrs>(&node.attrs);
  const auto axis = normalized(attrs != nullptr ? attrs->axis : 0, data_dims.size());
  if (!axis) return {};
  const std::int64_t extent = data_dims[static_cast<std::size_t>(*axis)];
  std::vector<std::int64_t> picks;
  for (std::int64_t index : indices->i) {
    if (index < -extent || index >= extent) return {};
    picks.push_back(index < 0 ? index + extent : index);
  }
  // Runs of consecutive indices: [start, end[.
  std::vector<std::pair<std::int64_t, std::int64_t>> runs;
  for (std::int64_t index : picks) {
    if (!runs.empty() && runs.back().second == index) {
      ++runs.back().second;
    } else {
      runs.emplace_back(index, index + 1);
    }
  }
  const TensorId out = node.outputs[0];
  const bool scalar = indices->dims.empty();
  std::vector<Node> made;
  std::vector<TensorId> parts;
  for (std::size_t k = 0; k < runs.size(); ++k) {
    Dims dims = data_dims;
    dims[static_cast<std::size_t>(*axis)] = runs[k].second - runs[k].first;
    const std::string tag = node.name + "_run" + std::to_string(k);
    const bool direct = runs.size() == 1 && !scalar;
    const TensorId part = direct ? out : add_activation(graph, tag, data_type, std::move(dims));
    made.push_back(Node{
        .name = tag,
        .op = OpKind::Slice,
        .inputs = {node.inputs[0], add_ints(graph, tag + "_starts", {runs[k].first}),
                   add_ints(graph, tag + "_ends", {runs[k].second}), add_ints(graph, tag + "_axes", {*axis})},
        .outputs = {part}});
    parts.push_back(part);
  }
  if (scalar) {
    made.push_back(Node{.name = node.name + "_drop",
                        .op = OpKind::Reshape,
                        .attrs = ReshapeAttrs{},
                        .inputs = {parts[0], add_ints(graph, node.name + "_shape", graph.tensors[out].dims)},
                        .outputs = {out}});
  } else if (runs.size() > 1) {
    made.push_back(Node{.name = node.name + "_join",
                        .op = OpKind::Concat,
                        .attrs = AxisAttrs{.axis = *axis},
                        .inputs = parts,
                        .outputs = {out}});
  }
  return made;
}

// --- Rank 5 brought down to rank 4 ---

bool squeezable(const Graph& graph, const Tensor& t, TensorId id) {
  return t.known && t.dims.size() == 5 && t.dims[0] == 1 && t.kind != TensorKind::Input &&
         !is_graph_output(graph, id);
}

// The axes of a node whose input 0 lost its first axis: each moves back one step, axis 0 can no longer be
// named.
std::optional<Dims> shifted(const Dims& axes) {
  Dims out;
  for (std::int64_t axis : axes) {
    const auto a = normalized(axis, 5);
    if (!a || *a == 0) return std::nullopt;
    out.push_back(*a - 1);
  }
  return out;
}

// The axes given as input index. Without them, the node works on its first axes, the leading 1 included.
bool shift_input(Graph& graph, Node& node, std::size_t index) {
  if (index >= node.inputs.size() || node.inputs[index] == kNoTensor) return false;
  const Value* value = constant_operand(graph, node, index);
  if (value == nullptr || value->type != DataType::I64) return false;
  auto axes = shifted(value->i);
  if (!axes) return false;
  node.inputs[index] = add_ints(graph, node.name + "_axes4", std::move(*axes));
  return true;
}

// Element-wise operations: right-aligned broadcasting, a leading 1 changes nothing.
constexpr std::array kBroadcastOnly{OpKind::Add,  OpKind::Sub,       OpKind::Mul,      OpKind::Div,
                                    OpKind::Relu, OpKind::LeakyRelu, OpKind::Sigmoid,  OpKind::Tanh,
                                    OpKind::Clip, OpKind::Cast,      OpKind::Identity, OpKind::Reciprocal,
                                    OpKind::Abs,  OpKind::Where,     OpKind::Equal};

// The shape written out (Reshape, Expand; Unsqueeze and Squeeze become Reshapes): the output's, already
// brought down.
bool rewrite_shape(Graph& graph, Node& node) {
  const Dims dims = graph.tensors[node.outputs[0]].dims;
  if (node.op != OpKind::Expand) {
    node.op = OpKind::Reshape;
    node.attrs = ReshapeAttrs{};
  }
  node.inputs = {node.inputs[0], add_ints(graph, node.name + "_shape4", dims)};
  return true;
}

bool shift_axis(Node& node) {
  auto* axis = std::get_if<AxisAttrs>(&node.attrs);
  auto* split = std::get_if<SplitAttrs>(&node.attrs);
  if (axis == nullptr && split == nullptr) return false;
  std::int64_t& a = axis != nullptr ? axis->axis : split->axis;
  const auto n = normalized(a, 5);
  if (!n || *n == 0) return false;
  a = *n - 1;
  return true;
}

bool shift_reduce(Graph& graph, Node& node) {
  auto* attrs = std::get_if<ReduceAttrs>(&node.attrs);
  const Value* axes = constant_operand(graph, node, 1);
  if (attrs == nullptr || axes == nullptr) return false;
  const bool single_second = axes->i.size() == 1 && normalized(axes->i[0], 5) == 1;
  if (!shift_input(graph, node, 1)) return false;
  if (attrs->keepdims) return true;
  // Without keepdims, removing axis 1 of a 1 × A × … amounts to reducing A while keeping the axis: the rank-4
  // output starts with this 1.
  if (!single_second) return false;
  attrs->keepdims = true;
  return true;
}

bool shift_perm(Node& node) {
  auto* attrs = std::get_if<TransposeAttrs>(&node.attrs);
  if (attrs == nullptr || attrs->perm.size() != 5 || attrs->perm[0] != 0) return false;
  Dims perm;
  for (std::size_t k = 1; k < 5; ++k) perm.push_back(attrs->perm[k] - 1);
  attrs->perm = std::move(perm);
  return true;
}

// Rewires a node whose input or output lost its first axis (rank5: input 0 had it).
bool rewire(Graph& graph, Node& node, bool rank5) {
  switch (node.op) {
    case OpKind::Reshape:
    case OpKind::Unsqueeze:
    case OpKind::Squeeze:
    case OpKind::Expand:
      return rewrite_shape(graph, node);
    case OpKind::Concat:
    case OpKind::Split:
      return !rank5 || shift_axis(node);
    case OpKind::Slice:
      return !rank5 || shift_input(graph, node, 3);
    case OpKind::ReduceMean:
    case OpKind::ReduceSum:
    case OpKind::ReduceL2:
      return !rank5 || shift_reduce(graph, node);
    case OpKind::Transpose:
      return shift_perm(node);
    default:
      return std::ranges::contains(kBroadcastOnly, node.op);
  }
}

std::optional<Graph> squeezed(const Graph& graph) {
  // Nothing of rank 5: no copy of the graph and its weights.
  bool any = false;
  for (TensorId id = 0; id < graph.tensors.size() && !any; ++id)
    any = squeezable(graph, graph.tensors[id], id);
  if (!any) return std::nullopt;
  Graph out = graph;
  std::vector<bool> changed(out.tensors.size(), false);
  for (TensorId id = 0; id < out.tensors.size(); ++id) {
    Tensor& t = out.tensors[id];
    if (!squeezable(out, t, id)) continue;
    changed[id] = true;
    t.dims.erase(t.dims.begin());
    if (t.kind == TensorKind::Constant) t.value.dims = t.dims;
  }
  if (std::ranges::none_of(changed, [](bool c) { return c; })) return std::nullopt;
  for (Node& node : out.nodes) {
    const auto touched = [&](TensorId id) { return id != kNoTensor && id < changed.size() && changed[id]; };
    const bool rank5 = !node.inputs.empty() && touched(node.inputs[0]);
    if (!std::ranges::any_of(node.inputs, touched) && !std::ranges::any_of(node.outputs, touched)) continue;
    if (!rewire(out, node, rank5)) return std::nullopt;
  }
  // Check: the recomputed shapes are the ones that were set.
  std::vector<Dims> expected;
  expected.reserve(out.tensors.size());
  for (const Tensor& t : out.tensors) expected.push_back(t.dims);
  if (!infer_shapes(out)) return std::nullopt;
  for (TensorId id = 0; id < expected.size(); ++id) {
    if (out.tensors[id].dims != expected[id]) return std::nullopt;
  }
  return out;
}

}  // namespace

int gathers_as_slices(Graph& graph) {
  int rewritten = 0;
  for (std::size_t index = 0; index < graph.nodes.size(); ++index) {
    if (graph.nodes[index].op != OpKind::Gather) continue;
    std::vector<Node> made = gather_slices(graph, graph.nodes[index]);
    if (made.empty()) continue;
    const std::size_t count = made.size();
    graph.nodes[index] = std::move(made.front());
    graph.nodes.insert(graph.nodes.begin() + static_cast<std::ptrdiff_t>(index) + 1,
                       std::make_move_iterator(made.begin() + 1), std::make_move_iterator(made.end()));
    index += count - 1;
    ++rewritten;
  }
  return rewritten;
}

int tiles_as_expands(Graph& graph) {
  int rewritten = 0;
  for (Node& node : graph.nodes) {
    if (node.op != OpKind::Tile) continue;
    const Dims& in = graph.tensors[node.inputs[0]].dims;
    const Dims out = graph.tensors[node.outputs[0]].dims;  // copy: add_ints grows graph.tensors
    // A repetition along an axis longer than 1 is not a broadcast.
    bool broadcast = in.size() == out.size();
    for (std::size_t a = 0; broadcast && a < in.size(); ++a) broadcast = in[a] == out[a] || in[a] == 1;
    if (!broadcast) continue;
    node.op = OpKind::Expand;
    node.inputs[1] = add_ints(graph, node.name + "_shape", out);
    ++rewritten;
  }
  return rewritten;
}

int squeeze_unit_batch(Graph& graph) {
  std::optional<Graph> out = squeezed(graph);
  if (!out) return 0;
  int count = 0;
  for (TensorId id = 0; id < graph.tensors.size(); ++id)
    if (graph.tensors[id].dims.size() == 5 && out->tensors[id].dims.size() == 4) ++count;
  graph = std::move(*out);
  return count;
}

}  // namespace kirari::lower
