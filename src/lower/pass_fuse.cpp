// Fusions: recognized pixel rearrangements, Conv + bias, Conv + residual, Conv + activation, SPAN's gate,
// Conv + DepthToSpace. A fusion only happens if the intermediate output has a single reader and is not a
// graph output.
#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>

#include "kernels/ref/half.h"
#include "lower/graph.h"
#include "lower/passes.h"

namespace kirari::lower {
namespace {

// Per-channel values of a constant that broadcasts over [N, channels, H, W] without changing its shape:
// scalar, [C, 1, 1] or [1, C, 1, 1].
std::optional<std::vector<float>> per_channel(const Value& value, std::int64_t channels) {
  if (value.type == DataType::I64 || value.dims.size() > 4) return std::nullopt;
  const std::size_t count = element_count(value.dims);
  Dims padded(4 - value.dims.size(), 1);
  padded.insert(padded.end(), value.dims.begin(), value.dims.end());
  if (padded[0] != 1 || padded[2] != 1 || padded[3] != 1) return std::nullopt;
  if (count == 1) return std::vector<float>(static_cast<std::size_t>(channels), value.f[0]);
  if (padded[1] != channels) return std::nullopt;
  return value.f;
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

// Conv without a fused activation; plain also requires it to be without a residual. The epilogue applies
// bias, residual then activation: an activation can still fuse after a residual, never the reverse.
ConvAttrs* open_conv(Node& node, bool plain) {
  auto* attrs = std::get_if<ConvAttrs>(&node.attrs);
  if (node.op != OpKind::Conv || attrs == nullptr) return nullptr;
  const Epilogue& e = attrs->epilogue;
  return (plain && e.residual) || e.act != Activation::None || e.gate ? nullptr : attrs;
}

ConvAttrs* plain_conv(Node& node) {
  return open_conv(node, true);
}

bool all_finite(const Value& weights, const Value& bias) {
  const auto finite = [](float v) { return std::isfinite(v); };
  return std::ranges::all_of(weights.f, finite) && std::ranges::all_of(bias.f, finite);
}

// Bias and weights after a per-channel operation y op c, with y the Conv's output.
bool fold_into_conv(Graph& graph, Node& conv, OpKind op, const std::vector<float>& c, bool round_half) {
  const Tensor& weights = graph.tensors[conv.inputs[kConvW]];
  const std::int64_t channels = weights.dims[0];
  if (channels == 0) return false;
  const std::size_t per_out = element_count(weights.dims) / static_cast<std::size_t>(channels);
  const bool has_bias = conv.inputs.size() > kConvB && conv.inputs[kConvB] != kNoTensor;
  const Value* bias = constant_operand(graph, conv, kConvB);
  if (has_bias && bias == nullptr) return false;  // bias computed at run time: nothing to fold
  if (op == OpKind::Div && std::ranges::find(c, 0.0F) != c.end()) return false;
  Value w = weights.value;
  Value b = bias != nullptr ? *bias : make_value(w.type, Dims{channels});
  for (std::size_t m = 0; m < static_cast<std::size_t>(channels); ++m) {
    switch (op) {
      case OpKind::Add:
        b.f[m] += c[m];
        break;
      case OpKind::Sub:
        b.f[m] -= c[m];
        break;
      case OpKind::Mul:
      case OpKind::Div: {
        auto scale = [&](float v) { return op == OpKind::Mul ? v * c[m] : v / c[m]; };
        b.f[m] = scale(b.f[m]);
        for (std::size_t k = 0; k < per_out; ++k) w.f[(m * per_out) + k] = scale(w.f[(m * per_out) + k]);
        break;
      }
      default:
        return false;
    }
  }
  // A graph that stays in float16 gets its fused weights and bias rounded once here, as the GPU will hold
  // them, so the interpreter computes with the same values. A graph the engine will compute in float keeps
  // them unrounded (ir.h: a computed F16 value need not be representable).
  if (round_half && w.type == DataType::F16) {
    for (float& v : w.f) v = kernels::ref::round_to_half(v);
  }
  if (round_half && b.type == DataType::F16) {
    for (float& v : b.f) v = kernels::ref::round_to_half(v);
  }
  // A product beyond 65504 becomes infinite in float16 (or in float beyond its range) where the Conv then the
  // Mul or Div stays finite: such a fusion is not made.
  if (!all_finite(w, b)) return false;
  if (op == OpKind::Mul || op == OpKind::Div)
    conv.inputs[kConvW] = add_constant(graph, conv.name + "/weights", std::move(w));
  if (conv.inputs.size() <= kConvB) conv.inputs.resize(kConvB + 1, kNoTensor);
  conv.inputs[kConvB] = add_constant(graph, conv.name + "/bias", std::move(b));
  return true;
}

// Tries to fuse the reader of Conv n; returns true if the graph changed.
bool try_bias(Graph& graph, std::size_t n, GraphIndex& index, bool round_half) {
  Node& conv = graph.nodes[n];
  const ConvAttrs* attrs = plain_conv(conv);
  // A fused DepthToSpace leaves m / b² output channels: it takes no per-channel constant here.
  if (attrs == nullptr || attrs->epilogue.space != 0 || constant_operand(graph, conv, kConvW) == nullptr)
    return false;
  const TensorId y = conv.outputs[0];
  const auto reader = index.sole_reader(y);
  if (!reader) return false;
  const Node& next = graph.nodes[*reader];
  const bool commutes = next.op == OpKind::Add || next.op == OpKind::Mul;
  if (next.op != OpKind::Add && next.op != OpKind::Sub && next.op != OpKind::Mul && next.op != OpKind::Div)
    return false;
  const std::size_t y_index = next.inputs[0] == y ? 0 : 1;
  if (y_index == 1 && !commutes) return false;
  const Value* c = constant_operand(graph, next, 1 - y_index);
  if (c == nullptr || graph.tensors[next.outputs[0]].dims != graph.tensors[y].dims) return false;
  const auto values = per_channel(*c, graph.tensors[y].dims[1]);
  if (!values || !fold_into_conv(graph, conv, next.op, *values, round_half)) return false;
  conv.outputs[0] = next.outputs[0];
  graph.nodes.erase(graph.nodes.begin() + static_cast<std::ptrdiff_t>(*reader));
  return true;
}

bool try_residual(Graph& graph, std::size_t n, GraphIndex& index) {
  ConvAttrs* attrs = plain_conv(graph.nodes[n]);
  if (attrs == nullptr) return false;
  const TensorId y = graph.nodes[n].outputs[0];
  const auto reader = index.sole_reader(y);
  if (!reader || graph.nodes[*reader].op != OpKind::Add) return false;
  const Node& add = graph.nodes[*reader];
  const TensorId r = add.inputs[0] == y ? add.inputs[1] : add.inputs[0];
  const Tensor& yt = graph.tensors[y];
  if (graph.tensors[r].dims != yt.dims || graph.tensors[r].type != yt.type ||
      graph.tensors[add.outputs[0]].dims != yt.dims) {
    return false;
  }
  // The Conv takes the Add's place: the residual is already computed there.
  attrs->epilogue.residual = true;
  Node conv = std::move(graph.nodes[n]);
  conv.inputs.resize(kConvResidual + 1, kNoTensor);
  conv.inputs[kConvResidual] = r;
  conv.outputs[0] = add.outputs[0];
  graph.nodes[*reader] = std::move(conv);
  graph.nodes.erase(graph.nodes.begin() + static_cast<std::ptrdiff_t>(n));
  return true;
}

// Sub(Relu(x), Mul(slope, Relu(Neg(x)))), one slope for the whole tensor: the Sub becomes LeakyRelu(x). The
// four others stay for their other readers: GMFSS shares Relu(x) and Relu(−x) between two such functions of
// x.
bool try_leaky_relu(Graph& graph, std::size_t n, GraphIndex& index) {
  const auto writer = [&](TensorId id, OpKind op) -> const Node* {
    const std::size_t at = index.producer(id);
    return at != kNoNode && graph.nodes[at].op == op ? &graph.nodes[at] : nullptr;
  };
  Node& sub = graph.nodes[n];
  if (sub.op != OpKind::Sub) return false;
  const Node* positive = writer(sub.inputs[0], OpKind::Relu);
  const Node* scaled = writer(sub.inputs[1], OpKind::Mul);
  if (positive == nullptr || scaled == nullptr) return false;
  const TensorId x = positive->inputs[0];
  if (graph.tensors[sub.outputs[0]].dims != graph.tensors[x].dims) return false;
  for (const std::size_t side : {0U, 1U}) {
    const Value* slope = constant_operand(graph, *scaled, side);
    const Node* negative = writer(scaled->inputs[1 - side], OpKind::Relu);
    const Node* opposite = negative != nullptr ? writer(negative->inputs[0], OpKind::Neg) : nullptr;
    if (slope == nullptr || slope->f.size() != 1 || opposite == nullptr || opposite->inputs[0] != x) continue;
    sub.op = OpKind::LeakyRelu;
    sub.attrs = LeakyReluAttrs{.alpha = slope->f[0]};
    sub.inputs = {x};
    return true;
  }
  return false;
}

// Constant bounds of Clip, ±infinity if absent.
std::optional<std::pair<float, float>> clip_bounds(const Graph& graph, const Node& clip) {
  std::pair<float, float> bounds{-std::numeric_limits<float>::infinity(),
                                 std::numeric_limits<float>::infinity()};
  for (std::size_t k = 1; k < 3; ++k) {
    if (k >= clip.inputs.size() || clip.inputs[k] == kNoTensor) continue;
    const Value* value = constant_operand(graph, clip, k);
    if (value == nullptr || value->f.size() != 1) return std::nullopt;
    (k == 1 ? bounds.first : bounds.second) = value->f[0];
  }
  return bounds;
}

bool try_activation(Graph& graph, std::size_t n, GraphIndex& index) {
  ConvAttrs* attrs = open_conv(graph.nodes[n], false);
  if (attrs == nullptr) return false;
  const TensorId y = graph.nodes[n].outputs[0];
  const auto reader = index.sole_reader(y);
  if (!reader || graph.nodes[*reader].inputs[0] != y) return false;
  const Node& act = graph.nodes[*reader];
  Epilogue e;
  std::optional<TensorId> slope;
  switch (act.op) {
    case OpKind::Relu:
      e.act = Activation::Relu;
      break;
    case OpKind::LeakyRelu: {
      const auto* leaky = std::get_if<LeakyReluAttrs>(&act.attrs);
      if (leaky == nullptr) return false;
      e.act = Activation::LeakyRelu;
      e.alpha = leaky->alpha;
      break;
    }
    case OpKind::Sigmoid:
      e.act = Activation::Sigmoid;
      break;
    case OpKind::Tanh:
      e.act = Activation::Tanh;
      break;
    case OpKind::Clip: {
      const auto bounds = clip_bounds(graph, act);
      if (!bounds) return false;
      e.act = Activation::Clip;
      std::tie(e.lo, e.hi) = *bounds;
      break;
    }
    case OpKind::PRelu: {
      const Value* value = constant_operand(graph, act, 1);
      const auto values = value != nullptr ? per_channel(*value, graph.tensors[y].dims[1]) : std::nullopt;
      if (!values) return false;
      e.act = Activation::PRelu;
      const auto channels = static_cast<std::int64_t>(values->size());
      slope = add_constant(graph, act.name + "/slope",
                           Value{.type = graph.tensors[y].type, .dims = {channels}, .f = *values});
      break;
    }
    default:
      return false;
  }
  Node& conv = graph.nodes[n];
  // Only the activation: the residual and a fused DepthToSpace stay.
  attrs->epilogue.act = e.act;
  attrs->epilogue.alpha = e.alpha;
  attrs->epilogue.lo = e.lo;
  attrs->epilogue.hi = e.hi;
  if (slope) {
    conv.inputs.resize(kConvSlope + 1, kNoTensor);
    conv.inputs[kConvSlope] = *slope;
  }
  conv.outputs[0] = graph.nodes[*reader].outputs[0];
  graph.nodes.erase(graph.nodes.begin() + static_cast<std::ptrdiff_t>(*reader));
  return true;
}

// Gate: m = Mul(s, a), s = Add(x, r), a = Conv(x) of x's shape, a and s read by m alone.
bool try_gate(Graph& graph, std::size_t m, GraphIndex& index) {
  const Node& mul = graph.nodes[m];
  if (mul.op != OpKind::Mul || mul.inputs.size() != 2 || mul.inputs[0] == mul.inputs[1]) return false;
  for (std::size_t side = 0; side < 2; ++side) {
    const TensorId a = mul.inputs[side];
    const TensorId s = mul.inputs[1 - side];
    const std::size_t conv_at = index.producer(a);
    const std::size_t add_at = index.producer(s);
    if (conv_at == kNoNode || add_at == kNoNode) continue;
    Node& conv = graph.nodes[conv_at];
    const Node& add = graph.nodes[add_at];
    auto* attrs = std::get_if<ConvAttrs>(&conv.attrs);
    if (conv.op != OpKind::Conv || attrs == nullptr || attrs->epilogue.residual || attrs->epilogue.gate ||
        add.op != OpKind::Add || add.inputs.size() != 2)
      continue;
    if (index.sole_reader(a) != m || index.sole_reader(s) != m) continue;
    const TensorId x = conv.inputs[kConvX];
    if (add.inputs[0] != x && add.inputs[1] != x) continue;
    const TensorId r = add.inputs[0] == x ? add.inputs[1] : add.inputs[0];
    const Tensor& xt = graph.tensors[x];
    const Tensor& out = graph.tensors[mul.outputs[0]];
    if (!xt.known || graph.tensors[a].dims != xt.dims || graph.tensors[r].dims != xt.dims ||
        out.dims != xt.dims || graph.tensors[r].type != xt.type || out.type != graph.tensors[a].type)
      continue;
    attrs->epilogue.gate = true;
    conv.inputs.resize(std::max(conv.inputs.size(), kConvResidual + 1), kNoTensor);
    conv.inputs[kConvResidual] = r;
    conv.outputs[0] = mul.outputs[0];
    // The Conv takes the Mul's place, after the Add and itself: r is computed there.
    graph.nodes[m] = std::move(conv);
    for (const std::size_t gone : {std::max(conv_at, add_at), std::min(conv_at, add_at)})
      graph.nodes.erase(graph.nodes.begin() + static_cast<std::ptrdiff_t>(gone));
    return true;
  }
  return false;
}

// DepthToSpace d whose input comes from a Conv that it alone reads: the Conv writes its output.
bool try_space(Graph& graph, std::size_t d, GraphIndex& index) {
  const Node& space = graph.nodes[d];
  const auto* block = std::get_if<BlockAttrs>(&space.attrs);
  if (space.op != OpKind::DepthToSpace || block == nullptr || block->blocksize < 2 || space.inputs.empty())
    return false;
  const TensorId t = space.inputs[0];
  const std::size_t conv_at = index.producer(t);
  if (conv_at == kNoNode || index.sole_reader(t) != d) return false;
  Node& conv = graph.nodes[conv_at];
  auto* attrs = std::get_if<ConvAttrs>(&conv.attrs);
  if (conv.op != OpKind::Conv || attrs == nullptr || attrs->epilogue.space != 0) return false;
  const Tensor& out = graph.tensors[space.outputs[0]];
  if (!graph.tensors[t].known || !out.known || out.type != graph.tensors[t].type) return false;
  attrs->epilogue.space = block->blocksize;
  attrs->epilogue.space_mode = block->mode;
  conv.outputs[0] = space.outputs[0];
  graph.nodes.erase(graph.nodes.begin() + static_cast<std::ptrdiff_t>(d));
  return true;
}

// An image that the network's caller holds in planes, too wide for the kernels that read planes.
bool wide_in_planes(const Graph& graph, TensorId id, const OptimizeOptions& options) {
  const Tensor& t = graph.tensors[id];
  if (t.dims.size() != 4 || t.dims[1] < kNhwcMinChannels) return false;
  if (is_graph_input(graph, id))
    return !options.input_nhwc_external || t.dims[1] < options.input_nhwc_min_channels;
  return is_graph_output(graph, id) && !options.output_nhwc_external;
}

// LeakyRelu whose every reader is a Conv that takes it as its image: each applies it as it reads the source,
// as the larger of v and slope × v, which every slope up to 1 allows.
bool try_input_activation(Graph& graph, std::size_t n, GraphIndex& index, const OptimizeOptions& options) {
  const Node& act = graph.nodes[n];
  const auto* leaky = std::get_if<LeakyReluAttrs>(&act.attrs);
  if (act.op != OpKind::LeakyRelu || leaky == nullptr || !std::isfinite(leaky->alpha) || leaky->alpha >= 1.0F)
    return false;
  const TensorId x = act.inputs[0];
  const TensorId y = act.outputs[0];
  const std::span<const std::size_t> readers = index.readers(y);
  if (readers.empty() || is_graph_output(graph, y) || wide_in_planes(graph, x, options)) return false;
  const bool all = std::ranges::all_of(readers, [&](std::size_t r) {
    const Node& conv = graph.nodes[r];
    const auto* attrs = std::get_if<ConvAttrs>(&conv.attrs);
    return conv.op == OpKind::Conv && attrs != nullptr && attrs->in_slope == 1.0F && !attrs->epilogue.gate &&
           conv.inputs[kConvX] == y && std::ranges::count(conv.inputs, y) == 1;
  });
  if (!all) return false;
  for (const std::size_t r : readers) {
    Node& conv = graph.nodes[r];
    std::get<ConvAttrs>(conv.attrs).in_slope = leaky->alpha;
    conv.inputs[kConvX] = x;
  }
  graph.nodes.erase(graph.nodes.begin() + static_cast<std::ptrdiff_t>(n));
  return true;
}

// After a fusion, the node at index n has changed: it is examined again.
template <class Fn>
int fuse_each(Graph& graph, Fn&& fuse) {
  int fused = 0;
  GraphIndex index(graph);  // rebuilt only after each fusion, not at each candidate
  for (std::size_t n = 0; n < graph.nodes.size();) {
    if (fuse(graph, n, index)) {
      index.invalidate();
      ++fused;
    } else {
      ++n;
    }
  }
  return fused;
}

}  // namespace

// A Conv can absorb several operations in a row (Mul then Add): fuse_each examines it again.
int fuse_conv_bias(Graph& graph, bool round_half) {
  return fuse_each(graph, [round_half](Graph& g, std::size_t n, GraphIndex& index) {
    return try_bias(g, n, index, round_half);
  });
}

int fuse_leaky_relus(Graph& graph) {
  return fuse_each(graph, try_leaky_relu);
}

int fuse_residuals(Graph& graph) {
  return fuse_each(graph, try_residual);
}

int fuse_activations(Graph& graph) {
  return fuse_each(graph, try_activation);
}

int fuse_spaces(Graph& graph) {
  return fuse_each(graph, try_space);
}

int fuse_input_activations(Graph& graph, const OptimizeOptions& options) {
  return fuse_each(graph, [&options](Graph& g, std::size_t n, GraphIndex& index) {
    return try_input_activation(g, n, index, options);
  });
}

// Two nodes before the Mul disappear at each fusion: restart from the beginning rather than skip one
// (fuse_each examines the changed node's index again).
int fuse_gates(Graph& graph) {
  int fused = 0;
  GraphIndex index(graph);
  for (std::size_t m = 0; m < graph.nodes.size();) {
    if (try_gate(graph, m, index)) {
      index.invalidate();
      ++fused;
      m = 0;
    } else {
      ++m;
    }
  }
  return fused;
}

}  // namespace kirari::lower
