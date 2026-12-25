// The held_stride variant of a float16 Conv; the contract is in conv_held_stride.h.
#include "gpu/vulkan/backend/net/conv_held_stride.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "kernels/ref/half.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace detail {

// --- Shape ---

std::uint32_t HeldStrideShape::shared_bytes() const {
  const std::uint32_t inputs = seats() * 5;                           // nine columns and two rows of a pair
  const std::uint32_t sums = (seats() >> rounds) * (4 * owners + 1);  // four columns
  return (inputs + sums) * 16;
}

std::optional<HeldStrideShape> held_stride_cut(std::uint32_t cin, std::uint32_t cout, const Target& target) {
  HeldStrideShape s{.cin = cin, .cout = cout};
  s.rounds = s.seats() >= HeldStrideShape::kSubgroup ? 2 : 1;
  const std::uint32_t most = 2 * s.seats() <= HeldStrideShape::kSubgroup ? 1 : 5;  // subgroups
  std::optional<HeldStrideShape> best;
  for (s.owners = 1; s.owners <= cout / 8; ++s.owners) {
    if (!s.whole() || s.subgroups() > most || s.lanes() > target.max_workgroup_invocations ||
        s.shared_bytes() > target.max_shared_memory)
      continue;
    // The fullest subgroups, then the most outputs.
    if (!best || s.lanes() * best->subgroups() >= best->lanes() * s.subgroups()) best = s;
  }
  return best;
}

// --- Candidates ---

bool held_stride_suits(const lower::Graph& graph, const lower::Node& node) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (node.op != lower::OpKind::Conv || attrs == nullptr || attrs->group != 1 ||
      constant_input(graph, node, lower::kConvW) == nullptr)
    return false;
  const auto pixels = [](const lower::Tensor& t) {
    return t.known && t.dims.size() == 4 && t.type == lower::DataType::F16 &&
           t.layout == lower::Layout::Nhwc16;
  };
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (!pixels(graph.tensors[node.inputs[lower::kConvX]]) || !pixels(y) || y.dims[1] % 8 != 0) return false;
  const lower::Epilogue& end = attrs->epilogue;
  if (end.residual && !pixels(graph.tensors[node.inputs[lower::kConvResidual]])) return false;
  const auto win = conv_window(graph, node);
  return win && win->kh == 3 && win->kw == 3 && win->sh == 2 && win->sw == 2 && win->dh == 1 &&
         win->dw == 1 && win->pt == 1 && win->pl == 1 && !end.gate && end.space <= 1 &&
         end.act != lower::Activation::PRelu;
}

void add_held_stride_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                                std::vector<KernelChoice>& out) {
  if (!target.resident || !held_stride_suits(graph, node)) return;
  const std::optional<HeldStrideShape> cut =
      held_stride_cut(static_cast<std::uint32_t>(graph.tensors[node.inputs[lower::kConvX]].dims[1]),
                      static_cast<std::uint32_t>(graph.tensors[node.outputs[0]].dims[1]), target);
  if (!cut) return;
  constexpr std::uint32_t kAtOnce = 12;  // subgroups of a unit: three for each of its schedulers
  constexpr std::uint32_t kUnits = 32;   // of a card that does not say
  const std::uint32_t units = target.compute_units == 0 ? kUnits : target.compute_units;
  const std::uint32_t groups =
      std::max(1U, units * (kAtOnce / cut->subgroups()) / cut->shares()) * cut->shares();
  out.push_back({.variant = std::string(kHeldStride), .tuning = {cut->owners, cut->rounds, groups}});
}

// --- Weights ---

std::vector<std::uint16_t> held_stride_weights(std::span<const float> weights, const HeldStrideShape& s) {
  constexpr std::size_t kTaps = 9;
  const std::size_t seats = s.seats();
  const std::size_t lanes = s.lanes();
  std::vector<std::uint16_t> halves(std::size_t{s.shares()} * HeldStrideShape::kHeld * lanes * 2, 0);
  for (std::size_t o = 0; o < s.cout; ++o) {
    const std::size_t share = o / (std::size_t{8} * s.owners);
    const std::size_t owner = o / 8 % s.owners;
    for (std::size_t i = 0; i < s.cin; ++i) {
      const std::size_t pair = i / 2;
      // An invocation begins with the outputs that it keeps in the rounds.
      const std::size_t kept = (s.rounds >= 1 ? 2 * (pair & 1U) : 0) ^ (s.rounds >= 2 ? pair >> 1U & 1U : 0);
      const std::size_t place = (o / 2 % 4) ^ kept;
      for (std::size_t t = 0; t < kTaps; ++t) {
        const std::size_t held = (((t * 2) + (i % 2)) * 4) + place;
        const std::size_t four =
            (((share * (HeldStrideShape::kHeld / 4)) + (held / 4)) * lanes) + (owner * seats) + pair;
        halves[(((four * 4) + (held % 4)) * 2) + (o % 2)] =
            kernels::ref::float_to_half(weights[(((o * s.cin) + i) * kTaps) + t]);
      }
    }
  }
  return halves;
}

}  // namespace detail

// --- Lowering ---

std::expected<void, Refusal> Lowerer::conv_held_stride(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  if (choice.tuning.size() != 3 || !detail::held_stride_suits(graph_, n))
    return detail::refuse_node(RefusalCode::InputMismatch, n, "held_stride does not suit it");
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  const detail::HeldStrideShape s{
      .cin = x->desc.c, .cout = y->desc.c, .owners = choice.tuning[0], .rounds = choice.tuning[1]};
  const std::uint32_t groups = choice.tuning[2];
  if (!s.whole() || groups == 0 || groups % s.shares() != 0)
    return detail::refuse_node(RefusalCode::InputMismatch, n, "held_stride tuning");
  detail::ConvConstants e;
  const auto residual = conv_residual(n, std::get<lower::ConvAttrs>(n.attrs).epilogue, e);
  if (!residual) return std::unexpected(residual.error());
  std::vector<std::uint32_t> constants =
      detail::conv_constants(x->desc, x->type, y->desc, y->type, *win, 1, e);
  constants.insert(constants.end(),
                   {s.owners, s.lanes(), s.seats(), s.rounds, target_.nvidia_tiles ? 1U : 0U});
  const std::vector<std::uint16_t> halves =
      detail::held_stride_weights(constant_input(graph_, n, lower::kConvW)->value.f, s);
  const std::span<const std::byte> bytes = std::as_bytes(std::span(halves));
  const Binding w{.kind = BindingKind::Blob, .index = add_blob({bytes.begin(), bytes.end()})};
  const Binding b{.kind = BindingKind::Blob,
                  .index = add_blob(channel_floats(constant_input(graph_, n, lower::kConvB), s.cout))};
  emit(index, "net_conv_held_stride_f16p", std::move(constants), {x->binding, w, b, *residual, y->binding},
       {}, {groups, 1, 1});
  program_.dispatches.back().by_address = true;
  return {};
}

}  // namespace kirari::gpu::vk::net
