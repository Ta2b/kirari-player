// SPAN's end-of-block gate fused into the Conv before it; the contract is in conv_gate.h.
#include "gpu/vulkan/backend/net/conv_gate.h"

#include <algorithm>
#include <bit>
#include <expected>
#include <variant>

#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

// 1 × 1 window with stride 1, without padding.
template <typename Window>
bool pointwise(const Window& win) {
  return win && win->kh == 1 && win->kw == 1 && win->sh == 1 && win->sw == 1 && win->pt == 0 && win->pl == 0;
}

// Can v, the output of the 3 × 3, stay in shared memory: no fused end that writes it otherwise, neither a
// graph output nor an alias.
bool private_result(const lower::Graph& graph, const lower::ConvAttrs& attrs, lower::TensorId v,
                    std::span<const lower::Alias> aliases) {
  if (attrs.epilogue.residual || attrs.epilogue.gate || attrs.epilogue.space > 1 ||
      std::ranges::contains(graph.outputs, v))
    return false;
  if (!aliases.empty() && aliases[v].parent != lower::kNoTensor) return false;
  return std::ranges::none_of(aliases, [&](const lower::Alias& a) { return a.parent == v; });
}

// The only node that reads v after node; nothing if there are several (v must then exist) or none.
std::optional<std::size_t> sole_reader(const lower::Graph& graph, std::size_t node, lower::TensorId v) {
  std::optional<std::size_t> reader;
  for (std::size_t k = node + 1; k < graph.nodes.size(); ++k) {
    if (!std::ranges::contains(graph.nodes[k].inputs, v)) continue;
    if (reader) return std::nullopt;
    reader = k;
  }
  return reader;
}

// SPAN's gate: a 1 × 1 Conv with a fused gate, read on v, with a residual distinct from v.
bool gate_attrs_ok(const lower::Node& g, lower::TensorId v) {
  const auto* ga = std::get_if<lower::ConvAttrs>(&g.attrs);
  if (g.op != lower::OpKind::Conv || ga == nullptr || !ga->epilogue.gate || ga->epilogue.residual ||
      ga->epilogue.space > 1 || ga->epilogue.act == lower::Activation::PRelu || ga->group != 1)
    return false;
  return g.inputs[lower::kConvX] == v && has_input(g, lower::kConvResidual) &&
         g.inputs[lower::kConvResidual] != v;
}

}  // namespace

std::optional<std::size_t> fused_gate(const lower::Graph& graph, std::size_t node,
                                      std::span<const lower::Alias> aliases) {
  const lower::Node& n = graph.nodes[node];
  const lower::TensorId v = n.outputs[0];
  if (!private_result(graph, std::get<lower::ConvAttrs>(n.attrs), v, aliases)) return std::nullopt;
  const std::optional<std::size_t> reader = sole_reader(graph, node, v);
  if (!reader) return std::nullopt;
  const lower::Node& g = graph.nodes[*reader];
  if (!gate_attrs_ok(g, v)) return std::nullopt;
  // The fused dispatch runs at the 3 × 3's rank and reads the gate's residual there: a residual written
  // between the two would be read before its producer.
  const lower::TensorId r = g.inputs[lower::kConvResidual];
  for (std::size_t k = node + 1; k < *reader; ++k) {
    if (std::ranges::count(graph.nodes[k].outputs, r) != 0) return std::nullopt;
  }
  const lower::Tensor* w = constant_input(graph, g, lower::kConvW);
  const lower::Tensor& out = graph.tensors[g.outputs[0]];
  const std::int64_t c = graph.tensors[v].dims.size() == 4 ? graph.tensors[v].dims[1] : 0;
  if (w == nullptr || w->dims != lower::Dims{c, c, 1, 1} || !pointwise(conv_window(graph, g)) || !out.known ||
      out.dims != graph.tensors[v].dims)
    return std::nullopt;
  return reader;
}

std::optional<std::size_t> packed_gate(const lower::Graph& graph, std::size_t node,
                                       std::span<const lower::Alias> aliases) {
  const std::optional<std::size_t> gate = fused_gate(graph, node, aliases);
  if (!gate || std::get<lower::ConvAttrs>(graph.nodes[node].attrs).epilogue.act == lower::Activation::PRelu)
    return std::nullopt;
  const auto by_eight = [&graph](lower::TensorId id) {
    const lower::Tensor& t = graph.tensors[id];
    return t.type == lower::DataType::F16 && t.layout == lower::Layout::Nhwc16;
  };
  const lower::Node& g = graph.nodes[*gate];
  return by_eight(g.outputs[0]) && by_eight(g.inputs[lower::kConvResidual]) ? gate : std::nullopt;
}

std::array<std::uint32_t, 5> gate_constants(const lower::Node& gate) {
  const lower::Epilogue& e = std::get<lower::ConvAttrs>(gate.attrs).epilogue;
  return {1, static_cast<std::uint32_t>(e.act), std::bit_cast<std::uint32_t>(e.alpha),
          std::bit_cast<std::uint32_t>(e.lo), std::bit_cast<std::uint32_t>(e.hi)};
}

}  // namespace detail

std::expected<Binding, Refusal> Lowerer::gate_residual(const lower::Node& gate, detail::ConvConstants& e) {
  auto r = bind(gate.inputs[lower::kConvResidual]);
  if (!r) return std::unexpected(r.error());
  e.tr = r->type;
  e.lr = r->desc.order;
  e.crp = r->desc.cp;
  return r->binding;
}

void Lowerer::absorb_gate(std::size_t conv, std::size_t gate) {
  absorbed_.resize(graph_.nodes.size(), false);
  absorbed_[gate] = true;
  // The output of the 3 × 3, never written, is stored in the gate's: its life thus starts at this node, and
  // the memory plan does not give it the place of a tensor that this dispatch still reads.
  aliases_.resize(graph_.tensors.size());
  aliases_[graph_.nodes[conv].outputs[0]] = {.parent = graph_.nodes[gate].outputs[0]};
}

}  // namespace kirari::gpu::vk::net
