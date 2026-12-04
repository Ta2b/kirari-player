// Abaissement du transformeur de GMFlow (graphe « paire » de GMFSS) : l'aiguillage de ses opérations hors des
// noyaux d'image (Gather, comparaisons et Where sont dans net/lower_strided.cpp), MatMul aux lots diffusés
// (net_mat_mul.comp), Softmax, LayerNormalization et InstanceNormalization (net_normalize.comp). Noyaux
// simples, une invocation par sortie ou un groupe par bloc : la parité avec l'interpréteur d'abord
// (lower/op_matrix.cpp), la vitesse ensuite.
#include <algorithm>
#include <array>
#include <format>
#include <optional>
#include <variant>

#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net {

using detail::refuse_node;

namespace {
// Les blocs d'un dispatch de net_normalize.comp sur une grille 2D, un groupe par bloc.
std::array<std::uint32_t, 3> block_groups(std::uint32_t blocks) {
  const std::uint32_t x = std::clamp<std::uint32_t>(blocks, 1, 32768);
  return {x, (blocks + x - 1) / x, 1};
}
// Les axes parcourus par bloc, dans la vue de rang 4 : l'axe de Softmax seul (le tenseur vu en avant, axe,
// après, à tout rang), ceux de [axis, rang) de LayerNormalization, les pixels (axes 2 et suivants)
// d'InstanceNormalization.
struct NormBlock {
  std::uint32_t mode = 0;  // 0 Softmax, 1 LayerNormalization, 2 InstanceNormalization
  std::uint32_t mask = 0;  // bit k : l'axe k de la vue parcouru
  std::uint32_t channel = 1;
  std::optional<Desc4> view;  // la vue de Softmax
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
    if (axis < 0 || axis >= r) return refuse_node(RefusalCode::ShapeInvalid, n, "axe hors du rang");
    block.view = softmax_view(dims, static_cast<std::size_t>(axis));
    block.mask = 1U << 2;
    return block;
  }
  if (rank > 4) return refuse_node(RefusalCode::ShapeInvalid, n, "rang 4 au plus");
  std::uint32_t from = 0;
  if (n.op == lower::OpKind::InstanceNormalization) {
    auto c = axis4(n, 1, rank);
    if (!c || rank < 3) return refuse_node(RefusalCode::ShapeInvalid, n, "rang 3 au moins (N, C, …)");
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
      return refuse_node(RefusalCode::OperatorUnknown, n, "aucun noyau Vulkan pour cet opérateur");
  }
}

std::expected<void, Refusal> Lowerer::mat_mul(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  auto a = bind(n.inputs[0]);
  if (!a) return std::unexpected(a.error());
  auto b = bind(n.inputs[1]);
  if (!b) return std::unexpected(b.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  // Facteurs de rang 2 au moins (lower/op_matrix.cpp) : vus en rang 4, les lots sont n et c.
  const auto lot = [](std::uint32_t f, std::uint32_t out) { return f == out || f == 1; };
  if (a->desc.w != b->desc.h || a->desc.h != y->desc.h || b->desc.w != y->desc.w ||
      !lot(a->desc.n, y->desc.n) || !lot(a->desc.c, y->desc.c) || !lot(b->desc.n, y->desc.n) ||
      !lot(b->desc.c, y->desc.c)) {
    return refuse_node(RefusalCode::ShapeInvalid, n, "facteurs et produit incompatibles");
  }
  const std::array tensors{*a, *b, *y};
  auto name = shader("net_mat_mul", tensors);
  if (!name) return std::unexpected(name.error());
  std::vector<std::uint32_t> push;
  put(push, a->desc);
  put(push, b->desc);
  put(push, y->desc);
  emit_linear(index, *name, {a->type, b->type, y->type}, {a->binding, b->binding, y->binding}, push,
              count_of(y->desc));
  return {};
}

std::expected<void, Refusal> Lowerer::normalize(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  const auto* attrs = std::get_if<lower::NormAttrs>(&n.attrs);
  if (attrs == nullptr) return refuse_node(RefusalCode::GraphInvalid, n, "attributs absents");
  auto x = bind(n.inputs[0], true);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0], true);
  if (!y) return std::unexpected(y.error());
  if (x->desc.order != 0 || y->desc.order != 0 || x->tensor->dims != y->tensor->dims)
    return refuse_node(RefusalCode::ShapeInvalid, n, "formes différentes ou tenseur Nhwc16");
  auto block = norm_block(n, *attrs, x->tensor->dims);
  if (!block) return std::unexpected(block.error());
  if (block->view) {
    x->desc = *block->view;
    y->desc = *block->view;
  }
  const std::uint32_t mode = block->mode;
  const std::uint32_t mask = block->mask;
  const std::uint32_t channel = block->channel;
  // Échelle et biais : ceux des normalisations, la sortie à leur place pour Softmax (jamais lus).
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
