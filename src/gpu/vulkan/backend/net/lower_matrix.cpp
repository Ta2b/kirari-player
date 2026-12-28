// Lowering of GMFlow's transformer (GMFSS's "pair" graph): the dispatching of its operations outside the
// image kernels (Gather, comparisons and Where are in net/lower_strided.cpp), MatMul with broadcast batches
// (net_mat_mul.comp), Softmax and LayerNormalization (net_normalize.comp), and InstanceNormalization, by
// lines where it can (net/instance_norm.h), otherwise with the same kernel as those two. The others are
// simple, one invocation per output or one group per block: parity with the interpreter first
// (lower/op_matrix.cpp), speed afterwards.
#include <algorithm>
#include <array>
#include <format>
#include <optional>
#include <span>
#include <variant>

#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net {

using detail::refuse_node;

namespace {
// The blocks of a net_normalize.comp dispatch on a 2D grid, one group per block.
std::array<std::uint32_t, 3> block_groups(std::uint32_t blocks) {
  const std::uint32_t x = std::clamp<std::uint32_t>(blocks, 1, 32768);
  return {x, (blocks + x - 1) / x, 1};
}
// The axes traversed per block, in the rank-4 view: Softmax's axis alone (the tensor seen as before, axis,
// after, at any rank), those of [axis, rank) for LayerNormalization, the pixels (axes 2 and after) for
// InstanceNormalization.
struct NormBlock {
  std::uint32_t mode = 0;  // 0 Softmax, 1 LayerNormalization, 2 InstanceNormalization
  std::uint32_t mask = 0;  // bit k: axis k of the view traversed
  std::uint32_t channel = 1;
  std::optional<Desc4> view;  // Softmax's view
};

Desc4 softmax_view(const lower::Dims& dims, std::size_t axis) {
  std::uint32_t before = 1;
  std::uint32_t after = 1;
  for (std::size_t k = 0; k < axis; ++k) before *= static_cast<std::uint32_t>(dims[k]);
  for (std::size_t k = axis + 1; k < dims.size(); ++k) after *= static_cast<std::uint32_t>(dims[k]);
  return {
      .n = 1, .c = before, .h = static_cast<std::uint32_t>(dims[axis]), .w = after, .order = 0, .cp = before};
}

std::expected<NormBlock, Refusal> norm_block(const lower::Node& n, const lower::NormAttrs& attrs,
                                             const lower::Dims& dims) {
  const std::size_t rank = dims.size();
  NormBlock block;
  if (n.op == lower::OpKind::Softmax) {
    const auto r = static_cast<std::int64_t>(rank);
    const std::int64_t axis = attrs.axis < 0 ? attrs.axis + r : attrs.axis;
    if (axis < 0 || axis >= r) return refuse_node(RefusalCode::ShapeInvalid, n, "axis outside the rank");
    block.view = softmax_view(dims, static_cast<std::size_t>(axis));
    block.mask = 1U << 2;
    return block;
  }
  if (rank > 4) return refuse_node(RefusalCode::ShapeInvalid, n, "rank 4 at most");
  std::uint32_t from = 0;
  if (n.op == lower::OpKind::InstanceNormalization) {
    auto c = axis4(n, 1, rank);
    if (!c || rank < 3) return refuse_node(RefusalCode::ShapeInvalid, n, "rank 3 at least (N, C, …)");
    block.mode = 2;
    block.channel = *c;
    from = *c + 1;
  } else {
    auto a = axis4(n, attrs.axis, rank);
    if (!a) return std::unexpected(a.error());
    block.mode = 1;
    from = *a;
  }
  for (std::uint32_t k = from; k < 4; ++k) block.mask |= 1U << k;
  return block;
}
}  // namespace

using detail::count_of;
using detail::dims_of;
using detail::put;
using detail::put_f;

std::expected<void, Refusal> Lowerer::transformer(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  switch (n.op) {
    case lower::OpKind::MatMul:
      return mat_mul(index);
    case lower::OpKind::Gather:
      return gather(index);
    case lower::OpKind::Greater:
    case lower::OpKind::Less:
    case lower::OpKind::GreaterOrEqual:
    case lower::OpKind::Equal:
      return compare(index);
    case lower::OpKind::Where:
      return where(index);
    case lower::OpKind::Not:
    case lower::OpKind::And:
      return logic(index);
    case lower::OpKind::Tile:
      return tile(index);
    case lower::OpKind::Softmax:
    case lower::OpKind::LayerNormalization:
    case lower::OpKind::InstanceNormalization:
      return normalize(index);
    default:
      return refuse_node(RefusalCode::OperatorUnknown, n, "no Vulkan kernel for this operator");
  }
}

std::expected<std::array<Lowerer::Bound, 3>, Refusal> Lowerer::product(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  auto a = bind(n.inputs[0]);
  if (!a) return std::unexpected(a.error());
  auto b = bind(n.inputs[1]);
  if (!b) return std::unexpected(b.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  // Factors of rank 2 at least (lower/op_matrix.cpp): seen at rank 4, the batches are n and c.
  const auto lot = [](std::uint32_t f, std::uint32_t out) { return f == out || f == 1; };
  if (a->desc.w != b->desc.h || a->desc.h != y->desc.h || b->desc.w != y->desc.w ||
      !lot(a->desc.n, y->desc.n) || !lot(a->desc.c, y->desc.c) || !lot(b->desc.n, y->desc.n) ||
      !lot(b->desc.c, y->desc.c)) {
    return refuse_node(RefusalCode::ShapeInvalid, n, "factors and product incompatible");
  }
  return std::array{*a, *b, *y};
}

std::expected<void, Refusal> Lowerer::mat_mul(std::size_t index) {
  const auto factors = product(index);
  if (!factors) return std::unexpected(factors.error());
  const std::span<const Bound> tensors = *factors;
  const Bound *a = tensors.data(), *b = a + 1, *y = a + 2;
  auto name = shader("net_mat_mul", tensors);
  if (!name) return std::unexpected(name.error());
  std::vector<std::uint32_t> push;
  put(push, a->desc);
  put(push, b->desc);
  put(push, y->desc);
  // Rows are read by four values, or two, where their length allows it. A group computes a tile of 16 rows by
  // 16 invocations, where the product fills one: its rows then share the columns of b that a group per row
  // would read again.
  constexpr std::uint32_t kSide = 16;
  const auto by = [](std::uint32_t length) { return length % 4 == 0 ? 4U : (length % 2 == 0 ? 2U : 1U); };
  const auto whole = [](std::uint32_t length) { return std::uint64_t{(length + kSide - 1) / kSide} * kSide; };
  const std::uint32_t outputs = by(y->desc.w);
  const std::uint32_t across = y->desc.w / outputs;
  const bool tiles = across >= kSide && y->desc.h >= kSide;
  const std::uint64_t invocations =
      tiles ? whole(across) * whole(y->desc.h) * y->desc.c * y->desc.n : count_of(y->desc) / outputs;
  emit_linear(index, *name, {a->type, b->type, y->type, outputs, by(a->desc.w), tiles ? kSide : 1U},
              {a->binding, b->binding, y->binding}, push, invocations);
  return {};
}

std::expected<void, Refusal> Lowerer::normalize(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  const auto* attrs = std::get_if<lower::NormAttrs>(&n.attrs);
  if (attrs == nullptr) return refuse_node(RefusalCode::GraphInvalid, n, "attributes missing");
  auto x = bind(n.inputs[0], true);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0], true);
  if (!y) return std::unexpected(y.error());
  // The shader walks any layout; Softmax's view and LayerNormalization's right-aligned scale are those of
  // Nchw.
  const bool nchw = x->desc.order == 0 && y->desc.order == 0;
  if ((!nchw && n.op != lower::OpKind::InstanceNormalization) || x->tensor->dims != y->tensor->dims)
    return refuse_node(RefusalCode::ShapeInvalid, n, "different shapes or Nhwc16 tensor");
  auto block = norm_block(n, *attrs, x->tensor->dims);
  if (!block) return std::unexpected(block.error());
  if (block->view) {
    x->desc = *block->view;
    y->desc = *block->view;
  }
  const std::uint32_t mode = block->mode;
  if (n.op == lower::OpKind::InstanceNormalization) {
    auto by_lines = instance_norm(index, *x, *y);
    if (!by_lines) return std::unexpected(by_lines.error());
    if (*by_lines) return {};
  }
  const std::uint32_t mask = block->mask;
  const std::uint32_t channel = block->channel;
  // Scale and bias: those of the normalizations, the output in their place for Softmax (never read).
  Bound scale = *y;
  Bound bias = *y;
  const bool has_bias = mode != 0 && has_input(n, 2);
  if (mode != 0) {
    auto s = bind(n.inputs[1]);
    if (!s) return std::unexpected(s.error());
    scale = *s;
    if (has_bias) {
      auto b = bind(n.inputs[2]);
      if (!b) return std::unexpected(b.error());
      bias = *b;
    }
  }
  const std::array tensors{*x, scale, bias, *y};
  auto name = shader("net_normalize", tensors);
  if (!name) return std::unexpected(name.error());
  std::vector<std::uint32_t> push;
  put(push, x->desc);
  put(push, scale.desc);
  put(push, bias.desc);
  put(push, y->desc);
  push.push_back(mask);
  put_f(push, attrs->epsilon);
  std::uint32_t blocks = 1;
  const std::array<std::uint32_t, 4> d = dims_of(x->desc);
  for (std::uint32_t k = 0; k < 4; ++k)
    if ((mask & (1U << k)) == 0) blocks *= d[k];
  const Binding none{};
  emit(index, *name, {x->type, scale.type, bias.type, y->type, mode, channel, has_bias ? 1U : 0U},
       {x->binding, mode != 0 ? scale.binding : none, has_bias ? bias.binding : none, y->binding}, push,
       block_groups(blocks));
  return {};
}

}  // namespace kirari::gpu::vk::net
