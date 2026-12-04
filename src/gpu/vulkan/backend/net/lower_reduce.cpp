// Abaissement des réductions : ReduceMean, ReduceSum et ReduceL2 (net_reduce.comp), CumSum
// (net_cum_sum.comp). Le reste est dans net/lower.cpp.
#include <algorithm>
#include <array>
#include <format>
#include <variant>

#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net {
namespace {
// Éléments par sortie à partir desquels une réduction prend un groupe de 256 fils par sortie.
constexpr std::uint32_t kReduceGroupFrom = 4096;
// En deux étages : des sorties d'au moins kReduceSplitFrom éléments, moins de kReduceSplitGroups en tout ;
// chacune en morceaux d'au moins kReduceGroupFrom éléments, jusqu'à kReduceSplitGroups groupes au premier
// étage (de quoi occuper toutes les unités d'une grande carte, et une seule lecture par élément).
constexpr std::uint32_t kReduceSplitFrom = 65536;
constexpr std::uint32_t kReduceSplitGroups = 512;
}  // namespace

using detail::count_of;
using detail::dims_of;
using detail::put;
using detail::refuse_node;

std::expected<void, Refusal> Lowerer::reduce(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  if (n.op == lower::OpKind::CumSum) return cum_sum(index);
  auto reduced = reduced_axes(graph_, n);
  if (!reduced) return std::unexpected(reduced.error());
  if (reduced->empty()) return unary(index);  // noop_with_empty_axes : une copie
  auto x = bind(n.inputs[0], true);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0], true);
  if (!y) return std::unexpected(y.error());
  if (y->desc.order != 0) return refuse_node(RefusalCode::ShapeInvalid, n, "sortie Nhwc16");
  // Au-delà du rang 4 (la fusion des fenêtres de GMFlow) : les axes voisins réduits ensemble réunis.
  if (x->tensor->dims.size() > 4) {
    auto view = collapse_axes(x->tensor->dims, *reduced);
    if (!view) return refuse_node(RefusalCode::ShapeInvalid, n, "plus de quatre groupes d'axes");
    x->desc = view->desc;
    *reduced = view->flags;
  }
  // La sortie vue avec 1 sur chaque axe réduit : keepdims ne change pas la mémoire.
  std::array<std::uint32_t, 4> kept = dims_of(x->desc);
  std::uint32_t mask = 0;
  const std::size_t skip = 4 - reduced->size();
  for (std::size_t k = 0; k < reduced->size(); ++k) {
    if (!(*reduced)[k]) continue;
    mask |= 1U << (skip + k);
    kept[skip + k] = 1;
  }
  const Desc4 out{.n = kept[0], .c = kept[1], .h = kept[2], .w = kept[3], .order = 0, .cp = kept[1]};
  const std::array tensors{*x, *y};
  auto name = shader("net_reduce", tensors);
  if (!name) return std::unexpected(name.error());
  const std::uint32_t mode = n.op == lower::OpKind::ReduceSum ? 1 : n.op == lower::OpKind::ReduceL2 ? 2 : 0;
  // Un groupe de 256 fils par sortie quand chacune réduit assez d'éléments pour les occuper ; en deux étages
  // quand les sorties sont trop peu nombreuses pour occuper la carte (net_reduce.comp).
  const std::uint32_t outputs = count_of(out);
  const std::uint32_t each = count_of(x->desc) / std::max<std::uint32_t>(1, outputs);
  const std::uint32_t parts = each >= kReduceSplitFrom && outputs < kReduceSplitGroups
                                  ? std::min(kReduceSplitGroups / outputs, each / kReduceGroupFrom)
                                  : 1;
  const auto push_for = [&](std::uint32_t p) {
    std::vector<std::uint32_t> push;
    put(push, x->desc);
    put(push, out);
    push.push_back(mask);
    push.push_back(p);
    return push;
  };
  if (parts > 1) {
    const Binding scratch{.kind = BindingKind::Scratch};
    program_.scratch_bytes =
        std::max<std::uint64_t>(program_.scratch_bytes, std::uint64_t{outputs} * parts * sizeof(float));
    emit_linear(index, *name, {x->type, y->type, mode, 2}, {x->binding, y->binding, scratch}, push_for(parts),
                std::uint64_t{outputs} * parts * 256);
    emit_linear(index, *name, {x->type, y->type, mode, 3}, {x->binding, y->binding, scratch}, push_for(parts),
                std::uint64_t{outputs} * 256);
    return {};
  }
  const std::uint32_t group = each >= kReduceGroupFrom ? 1 : 0;
  emit_linear(index, *name, {x->type, y->type, mode, group}, {x->binding, y->binding, Binding{}}, push_for(1),
              std::uint64_t{outputs} * (group != 0 ? 256 : 1));
  return {};
}

std::expected<void, Refusal> Lowerer::cum_sum(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  const auto* attrs = std::get_if<lower::CumSumAttrs>(&n.attrs);
  if (attrs == nullptr) return refuse_node(RefusalCode::GraphInvalid, n, "attributs absents");
  auto given = const_ints(graph_, n, 1);
  if (!given || given->size() != 1) return refuse_node(RefusalCode::ShapeInvalid, n, "axe non constant");
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  auto axis = axis4(n, (*given)[0], x->tensor->dims.size());
  if (!axis) return std::unexpected(axis.error());
  if (dims_of(x->desc) != dims_of(y->desc))
    return refuse_node(RefusalCode::ShapeInvalid, n, "formes d'entrée et de sortie différentes");
  const std::array tensors{*x, *y};
  auto name = shader("net_cum_sum", tensors);
  if (!name) return std::unexpected(name.error());
  std::vector<std::uint32_t> push;
  put(push, x->desc);
  put(push, y->desc);
  const std::uint32_t lines = count_of(y->desc) / std::max<std::uint32_t>(1, dims_of(y->desc)[*axis]);
  emit_linear(index, *name, {x->type, y->type, *axis, attrs->exclusive ? 1U : 0U, attrs->reverse ? 1U : 0U},
              {x->binding, y->binding}, push, lines);
  return {};
}

}  // namespace kirari::gpu::vk::net
