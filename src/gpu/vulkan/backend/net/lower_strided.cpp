// Lowering to net_strided.comp: the Nchw tensors of rank 5 to 8 that GMFlow passes through its windows
// (Reshape, Transpose, broadcast product), its Gathers of affine constant indices (the unfolding of the 3 × 3
// neighbourhoods of the refinement), its comparisons followed by a Cast to a float and its Where of a
// constant condition. One invocation per element, strides as signed integers: parity with the interpreter
// first.
#include <algorithm>
#include <array>
#include <bit>
#include <format>
#include <limits>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net {

using detail::put_f;
using detail::refuse_node;

namespace {

constexpr std::size_t kMaxRank = 8;

// Push block of net_strided.comp.
struct StridedPush {
  std::uint32_t base_a = 0;
  std::uint32_t base_b = 0;
  float value = 0.0F;
  lower::Dims dims;
  std::vector<std::int64_t> sa;
  std::vector<std::int64_t> sb;
};

std::vector<std::int64_t> row_strides(const lower::Dims& dims) {
  std::vector<std::int64_t> s(dims.size(), 1);
  for (std::size_t k = dims.size(); k-- > 1;) s[k - 1] = s[k] * dims[k];
  return s;
}

// Strides of an input broadcast over the output (right-aligned, 0 on an axis of size 1); empty otherwise.
std::vector<std::int64_t> broadcast_strides(const lower::Dims& in, const lower::Dims& out) {
  if (in.size() > out.size()) return {};
  const std::vector<std::int64_t> own = row_strides(in);
  std::vector<std::int64_t> s(out.size(), 0);
  const std::size_t skip = out.size() - in.size();
  for (std::size_t k = 0; k < in.size(); ++k) {
    if (in[k] != out[skip + k] && in[k] != 1) return {};
    s[skip + k] = in[k] == 1 ? 0 : own[k];
  }
  return s;
}

std::vector<std::uint32_t> push_words(const StridedPush& p) {
  std::vector<std::uint32_t> w{static_cast<std::uint32_t>(p.dims.size()), p.base_a, p.base_b};
  put_f(w, p.value);
  for (std::size_t k = 0; k < kMaxRank; ++k)
    w.push_back(k < p.dims.size() ? static_cast<std::uint32_t>(p.dims[k]) : 1U);
  for (const auto* s : {&p.sa, &p.sb}) {
    for (std::size_t k = 0; k < kMaxRank; ++k) {
      const std::int64_t v = k < s->size() ? (*s)[k] : 0;
      w.push_back(std::bit_cast<std::uint32_t>(static_cast<std::int32_t>(v)));
    }
  }
  return w;
}

std::uint32_t op_code(lower::OpKind op) {
  switch (op) {
    case lower::OpKind::Add:
      return 1;
    case lower::OpKind::Sub:
      return 2;
    case lower::OpKind::Mul:
      return 3;
    case lower::OpKind::Div:
      return 4;
    case lower::OpKind::Greater:
      return 7;
    case lower::OpKind::Less:
      return 8;
    case lower::OpKind::GreaterOrEqual:
      return 9;
    case lower::OpKind::Equal:
      return 10;
    default:
      return 0;
  }
}

// The indices of a Gather, if they are affine in their coordinates: the first, then one step per axis.
std::optional<std::pair<std::int64_t, std::vector<std::int64_t>>> affine_indices(const lower::Value& idx,
                                                                                 std::int64_t extent) {
  if (idx.i.empty()) return std::nullopt;
  const auto at = [&](std::size_t k) { return idx.i[k] < 0 ? idx.i[k] + extent : idx.i[k]; };
  const std::vector<std::int64_t> own = row_strides(idx.dims);
  std::vector<std::int64_t> step(idx.dims.size(), 0);
  for (std::size_t m = 0; m < idx.dims.size(); ++m)
    if (idx.dims[m] > 1) step[m] = at(static_cast<std::size_t>(own[m])) - at(0);
  for (std::size_t k = 0; k < idx.i.size(); ++k) {
    std::int64_t want = at(0);
    std::size_t rest = k;
    for (std::size_t m = idx.dims.size(); m-- > 0;) {
      want += static_cast<std::int64_t>(rest % static_cast<std::size_t>(idx.dims[m])) * step[m];
      rest /= static_cast<std::size_t>(idx.dims[m]);
    }
    if (at(k) != want || want < 0 || want >= extent) return std::nullopt;
  }
  return std::pair{at(0), std::move(step)};
}

}  // namespace

// --- Rank above 4 ---

bool Lowerer::takes_strided(const lower::Node& node) const {
  const auto big = [&](lower::TensorId id) {
    return id != lower::kNoTensor && graph_.tensors[id].dims.size() > 4;
  };
  if (!std::ranges::any_of(node.inputs, big) && !std::ranges::any_of(node.outputs, big)) return false;
  switch (node.op) {
    case lower::OpKind::Transpose:
    case lower::OpKind::Reshape:
    case lower::OpKind::Squeeze:
    case lower::OpKind::Unsqueeze:
    case lower::OpKind::Identity:
    case lower::OpKind::Cast:
    case lower::OpKind::Expand:
    case lower::OpKind::Add:
    case lower::OpKind::Sub:
    case lower::OpKind::Mul:
    case lower::OpKind::Div:
      return true;
    default:
      return false;
  }
}

std::expected<void, Refusal> Lowerer::emit_strided(std::size_t index, const Bound& a, const Bound& b,
                                                   const Bound& y, std::uint32_t op,
                                                   const StridedArgs& args) {
  const lower::Node& n = graph_.nodes[index];
  if (args.dims.size() > kMaxRank || args.dims.empty())
    return refuse_node(RefusalCode::ShapeInvalid, n, std::format("rank {}, 8 at most", args.dims.size()));
  if (a.desc.order != 0 || b.desc.order != 0 || y.desc.order != 0)
    return refuse_node(RefusalCode::ShapeInvalid, n, "Nhwc16 tensor");
  // The strides are pushed as 32-bit signed integers (push_words).
  const auto fits = [](std::int64_t v) {
    return v >= std::numeric_limits<std::int32_t>::min() && v <= std::numeric_limits<std::int32_t>::max();
  };
  if (!std::ranges::all_of(args.sa, fits) || !std::ranges::all_of(args.sb, fits))
    return refuse_node(RefusalCode::ShapeInvalid, n, "stride beyond 32 bits");
  const std::array tensors{a, b, y};
  auto name = shader("net_strided", tensors);
  if (!name) return std::unexpected(name.error());
  const StridedPush p{.base_a = args.base_a,
                      .base_b = args.base_b,
                      .value = args.value,
                      .dims = args.dims,
                      .sa = args.sa,
                      .sb = args.sb};
  emit_linear(index, *name, {a.type, b.type, y.type, op},
              {a.binding, op == 0 ? Binding{} : b.binding, y.binding}, push_words(p),
              lower::element_count(args.dims));
  return {};
}

std::expected<void, Refusal> Lowerer::strided(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  if (viewed(n)) return {};
  auto x = bind(n.inputs[0], true);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0], true);
  if (!y) return std::unexpected(y.error());
  const lower::Dims& in = x->tensor->dims;
  const lower::Dims& out = y->tensor->dims;
  StridedArgs args{.dims = out};
  std::uint32_t op = 0;
  Bound b = *x;
  switch (n.op) {
    case lower::OpKind::Transpose: {
      const auto* attrs = std::get_if<lower::TransposeAttrs>(&n.attrs);
      lower::Dims perm = attrs != nullptr ? attrs->perm : lower::Dims{};
      if (perm.empty())
        for (std::size_t k = in.size(); k-- > 0;) perm.push_back(static_cast<std::int64_t>(k));
      if (perm.size() != in.size())
        return refuse_node(RefusalCode::ShapeInvalid, n, "permutation of another rank");
      const std::vector<std::int64_t> own = row_strides(in);
      for (const std::int64_t p : perm) args.sa.push_back(own[static_cast<std::size_t>(p)]);
      break;
    }
    case lower::OpKind::Expand:
      args.sa = broadcast_strides(in, out);
      if (args.sa.empty()) return refuse_node(RefusalCode::ShapeInvalid, n, "broadcast impossible");
      break;
    case lower::OpKind::Add:
    case lower::OpKind::Sub:
    case lower::OpKind::Mul:
    case lower::OpKind::Div: {
      auto other = bind(n.inputs[1], true);
      if (!other) return std::unexpected(other.error());
      b = *other;
      op = op_code(n.op);
      args.sa = broadcast_strides(in, out);
      args.sb = broadcast_strides(b.tensor->dims, out);
      if (args.sa.empty() || args.sb.empty())
        return refuse_node(RefusalCode::ShapeInvalid, n, "broadcast impossible");
      break;
    }
    default:  // Reshape, Squeeze, Unsqueeze, Identity, Cast: the same memory, element by element
      if (lower::element_count(in) != lower::element_count(out))
        return refuse_node(RefusalCode::ShapeInvalid, n, "different element counts");
      args.dims = {static_cast<std::int64_t>(lower::element_count(out))};
      args.sa = {1};
      break;
  }
  return emit_strided(index, *x, b, *y, op, args);
}

std::expected<void, Refusal> Lowerer::gather(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  const lower::Value* idx = lower::constant_operand(graph_, n, 1);
  if (idx == nullptr || idx->type != lower::DataType::I64)
    return refuse_node(RefusalCode::OperatorUnknown, n, "no Vulkan kernel (indices computed at run time)");
  auto x = bind(n.inputs[0], true);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0], true);
  if (!y) return std::unexpected(y.error());
  const lower::Dims& in = x->tensor->dims;
  const auto* attrs = std::get_if<lower::AxisAttrs>(&n.attrs);
  const auto r = static_cast<std::int64_t>(in.size());
  std::int64_t axis = attrs != nullptr ? attrs->axis : 0;
  if (axis < 0) axis += r;
  if (axis < 0 || axis >= r) return refuse_node(RefusalCode::ShapeInvalid, n, "axis outside the rank");
  const auto a = static_cast<std::size_t>(axis);
  auto affine = affine_indices(*idx, in[a]);
  if (!affine) return refuse_node(RefusalCode::ShapeInvalid, n, "non-affine indices");
  const std::vector<std::int64_t> own = row_strides(in);
  StridedArgs args{.dims = y->tensor->dims, .base_a = static_cast<std::uint32_t>(affine->first * own[a])};
  for (std::size_t k = 0; k < a; ++k) args.sa.push_back(own[k]);
  for (const std::int64_t step : affine->second) args.sa.push_back(step * own[a]);
  for (std::size_t k = a + 1; k < in.size(); ++k) args.sa.push_back(own[k]);
  if (args.sa.size() != args.dims.size())
    return refuse_node(RefusalCode::ShapeInvalid, n, "output of a different rank than planned");
  return emit_strided(index, *x, *x, *y, 0, args);
}

// --- Comparisons and Where ---

std::expected<void, Refusal> Lowerer::compare(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  // The boolean (I64) is stored on the device as a float, 0 or 1. Read by a single Cast, the comparison
  // writes into that Cast's output, which no longer emits anything; read elsewhere (Not, And, Where: the
  // attention masks of GMFlow, too large for folding at 1080p), into its own output.
  if (lower::is_graph_output(graph_, n.outputs[0]))
    return refuse_node(RefusalCode::OperatorUnknown, n, "boolean at the graph output");
  const std::vector<std::vector<std::size_t>> readers = lower::consumers(graph_);
  const std::vector<std::size_t>& after = readers[n.outputs[0]];
  const bool into_cast = after.size() == 1 && graph_.nodes[after[0]].op == lower::OpKind::Cast;
  auto a = bind(n.inputs[0], true);
  if (!a) return std::unexpected(a.error());
  auto b = bind(n.inputs[1], true);
  if (!b) return std::unexpected(b.error());
  auto y = bind(into_cast ? graph_.nodes[after[0]].outputs[0] : n.outputs[0], true);
  if (!y) return std::unexpected(y.error());
  const lower::Dims& out = y->tensor->dims;
  StridedArgs args{.dims = out,
                   .sa = broadcast_strides(a->tensor->dims, out),
                   .sb = broadcast_strides(b->tensor->dims, out)};
  if (args.sa.empty() || args.sb.empty())
    return refuse_node(RefusalCode::ShapeInvalid, n, "broadcast impossible");
  if (auto ok = emit_strided(index, *a, *b, *y, op_code(n.op), args); !ok) return ok;
  if (into_cast) {
    // The Cast's output, written here, lives from this node on (the memory plan dates a life by its writer
    // in the graph): the boolean, never written, is stored in it, so the plan gives it no place of its own
    // and no tensor computed before the Cast takes the Cast output's place.
    absorbed_.resize(graph_.nodes.size(), false);
    absorbed_[after[0]] = true;
    aliases_.resize(graph_.tensors.size());
    aliases_[n.outputs[0]] = {.parent = graph_.nodes[after[0]].outputs[0]};
  }
  return {};
}

std::expected<void, Refusal> Lowerer::logic(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  auto a = bind(n.inputs[0], true);
  if (!a) return std::unexpected(a.error());
  const bool unary_not = n.op == lower::OpKind::Not;
  auto b = unary_not ? a : bind(n.inputs[1], true);
  if (!b) return std::unexpected(b.error());
  auto y = bind(n.outputs[0], true);
  if (!y) return std::unexpected(y.error());
  const lower::Dims& out = y->tensor->dims;
  StridedArgs args{.dims = out,
                   .sa = broadcast_strides(a->tensor->dims, out),
                   .sb = broadcast_strides(b->tensor->dims, out)};
  if (args.sa.empty() || args.sb.empty())
    return refuse_node(RefusalCode::ShapeInvalid, n, "broadcast impossible");
  return emit_strided(index, *a, *b, *y, unary_not ? 11U : 12U, args);
}

// Tile: each axis repeated r times becomes two axes of the output, (r, d), the first with zero stride.
std::expected<void, Refusal> Lowerer::tile(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  const lower::Value* repeats = lower::constant_operand(graph_, n, 1);
  if (repeats == nullptr || repeats->type != lower::DataType::I64)
    return refuse_node(RefusalCode::ShapeInvalid, n, "non-constant repeats");
  auto x = bind(n.inputs[0], true);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0], true);
  if (!y) return std::unexpected(y.error());
  const lower::Dims& in = x->tensor->dims;
  if (repeats->i.size() != in.size()) return refuse_node(RefusalCode::ShapeInvalid, n, "one repeat per axis");
  const std::vector<std::int64_t> own = row_strides(in);
  StridedArgs args;
  for (std::size_t k = 0; k < in.size(); ++k) {
    if (repeats->i[k] > 1) {
      args.dims.push_back(repeats->i[k]);
      args.sa.push_back(0);
    }
    args.dims.push_back(in[k]);
    args.sa.push_back(own[k]);
  }
  return emit_strided(index, *x, *x, *y, 0, args);
}

// A computed condition (a boolean stored as 0 and 1) between a tensor and a constant scalar.
std::expected<void, Refusal> Lowerer::where_computed(std::size_t index, float value, bool first_scalar) {
  const lower::Node& n = graph_.nodes[index];
  auto c = bind(n.inputs[0], true);
  if (!c) return std::unexpected(c.error());
  auto x = bind(n.inputs[first_scalar ? 2 : 1], true);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0], true);
  if (!y) return std::unexpected(y.error());
  const lower::Dims& out = y->tensor->dims;
  StridedArgs args{.dims = out,
                   .value = value,
                   .sa = broadcast_strides(x->tensor->dims, out),
                   .sb = broadcast_strides(c->tensor->dims, out)};
  if (args.sa.empty() || args.sb.empty())
    return refuse_node(RefusalCode::ShapeInvalid, n, "broadcast impossible");
  return emit_strided(index, *x, *c, *y, first_scalar ? 5U : 6U, args);
}

std::expected<void, Refusal> Lowerer::where(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  // Constant condition, one of the two values a constant scalar: the condition becomes a blob of 0 and 1.
  const lower::Value* cond = lower::constant_operand(graph_, n, 0);
  const lower::Value* first = lower::constant_operand(graph_, n, 1);
  const lower::Value* second = lower::constant_operand(graph_, n, 2);
  const bool first_scalar = first != nullptr && first->f.size() == 1;
  const bool second_scalar = second != nullptr && second->f.size() == 1;
  if (first_scalar == second_scalar)
    return refuse_node(RefusalCode::OperatorUnknown, n, "two tensor values or two scalars");
  if (cond == nullptr) return where_computed(index, first_scalar ? first->f[0] : second->f[0], first_scalar);
  if (cond->type != lower::DataType::I64)
    return refuse_node(RefusalCode::OperatorUnknown, n, "condition that is not a boolean");
  auto x = bind(n.inputs[first_scalar ? 2 : 1], true);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0], true);
  if (!y) return std::unexpected(y.error());
  std::vector<float> flags(cond->i.size());
  std::ranges::transform(cond->i, flags.begin(), [](std::int64_t v) { return v != 0 ? 1.0F : 0.0F; });
  lower::Tensor blob{.type = lower::DataType::F32, .dims = cond->dims};
  blob.value = lower::Value{.type = lower::DataType::F32, .dims = cond->dims, .f = std::move(flags)};
  Bound c{.binding = {.kind = BindingKind::Blob, .index = add_blob(constant_blob(blob))},
          .desc = {},
          .type = 0,
          .tensor = &graph_.tensors[n.inputs[0]]};
  const lower::Dims& out = y->tensor->dims;
  StridedArgs args{.dims = out,
                   .value = first_scalar ? first->f[0] : second->f[0],
                   .sa = broadcast_strides(x->tensor->dims, out),
                   .sb = broadcast_strides(cond->dims, out)};
  if (args.sa.empty() || args.sb.empty())
    return refuse_node(RefusalCode::ShapeInvalid, n, "broadcast impossible");
  return emit_strided(index, *x, c, *y, first_scalar ? 5 : 6, args);
}

}  // namespace kirari::gpu::vk::net
