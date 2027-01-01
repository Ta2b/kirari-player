// The normalization by lines and what it fuses; the contract is in instance_norm.h.
#include "gpu/vulkan/backend/net/instance_norm.h"

#include <algorithm>
#include <expected>
#include <utility>

#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

constexpr std::uint32_t kGroup = 256;                     // invocations
constexpr std::uint32_t kSharedBytes = kGroup * 8U * 8U;  // `partial` of net_instance_norm_f16.comp
// A run takes at least this many steps, so that adding up a group's lanes stays small beside them; and an
// image has at most this many runs, that the second dispatch adds up one after the other.
constexpr std::uint32_t kSteps = 16;
constexpr std::uint32_t kRuns = 256;

bool same_storage(const lower::Graph& graph, lower::TensorId a, lower::TensorId b) {
  const lower::Tensor& x = graph.tensors[a];
  const lower::Tensor& y = graph.tensors[b];
  return x.known && y.known && x.type == y.type && x.layout == y.layout && x.dims == y.dims;
}

}  // namespace

std::optional<NormRuns> norm_runs(const Desc4& x, const Target& target) {
  if (!target.f16_math || target.max_shared_memory < kSharedBytes ||
      target.max_workgroup_invocations < kGroup || x.order != 1 || x.cp != ckp(x) || x.cp > 8 * kGroup)
    return std::nullopt;
  NormRuns r{.across = x.cp / 8};
  const std::uint64_t lines = std::uint64_t{x.h} * x.w * r.across;
  if (lines == 0 || lines * x.n > UINT32_MAX) return std::nullopt;
  r.lines = static_cast<std::uint32_t>(lines);
  r.width = kGroup / r.across * r.across;
  r.run = r.width * std::max(kSteps, div_up(r.lines, r.width * kRuns));
  r.runs = div_up(r.lines, r.run);
  r.scratch_bytes = (std::uint64_t{r.runs} + 1) * x.n * x.cp * 2 * sizeof(float);
  return r;
}

NormTail norm_tail(const lower::Graph& graph, std::size_t node, std::span<const lower::Alias> aliases) {
  NormTail tail{.output = graph.nodes[node].outputs[0]};
  // The operation that alone reads what the chain gives so far, and gives as much, stored alike.
  const auto next = [&](lower::OpKind op) -> std::optional<std::size_t> {
    if (!unseen(graph, tail.output, aliases)) return std::nullopt;
    const std::optional<std::size_t> reader = sole_reader(graph, node, tail.output);
    if (!reader || graph.nodes[*reader].op != op ||
        !same_storage(graph, tail.output, graph.nodes[*reader].outputs[0]))
      return std::nullopt;
    return reader;
  };
  const auto take = [&](std::size_t reader) {
    tail.nodes.push_back(reader);
    tail.output = graph.nodes[reader].outputs[0];
  };
  if (const auto relu = next(lower::OpKind::Relu)) {
    tail.first_relu = true;
    take(*relu);
  }
  const auto add = next(lower::OpKind::Add);
  if (!add) return tail;
  const lower::Node& sum = graph.nodes[*add];
  const lower::TensorId other = sum.inputs[0] == tail.output ? sum.inputs[1] : sum.inputs[0];
  // The dispatch runs at the rank of the normalization: a tensor written after it would be read too early.
  const auto between = std::span(graph.nodes).subspan(node, *add - node);
  const bool late = std::ranges::any_of(
      between, [&](const lower::Node& n) { return std::ranges::contains(n.outputs, other); });
  if (other == tail.output || late || !same_storage(graph, other, tail.output)) return tail;
  tail.residual = other;
  take(*add);
  if (const auto relu = next(lower::OpKind::Relu)) {
    tail.last_relu = true;
    take(*relu);
  }
  return tail;
}

}  // namespace detail

std::expected<bool, Refusal> Lowerer::instance_norm(std::size_t index, const Bound& x, const Bound& y) {
  const lower::Node& n = graph_.nodes[index];
  const auto runs = detail::norm_runs(x.desc, target_);
  const auto alike = [&](const Bound& b) { return b.type == 1 && b.desc == x.desc; };
  if (!runs || x.type != 1 || !alike(y)) return false;
  auto scale = bind(n.inputs[1]);
  if (!scale) return std::unexpected(scale.error());
  Bound bias;
  const bool has_bias = has_input(n, 2);
  if (has_bias) {
    auto b = bind(n.inputs[2]);
    if (!b) return std::unexpected(b.error());
    bias = *b;
  }
  // The nodes that follow, unless one of their tensors is stored otherwise (a slice of a Concat).
  detail::NormTail tail;
  Bound to = y;
  Bound residual;
  if (fuse_) {
    detail::NormTail found = detail::norm_tail(graph_, index, aliases_);
    auto last = bind(found.output);
    if (!last) return std::unexpected(last.error());
    bool fits = alike(*last);
    if (found.residual) {
      auto r = bind(*found.residual);
      if (!r) return std::unexpected(r.error());
      residual = *r;
      fits = fits && alike(residual);
    }
    if (fits) {
      tail = std::move(found);
      to = *last;
    }
  }
  if (!tail.residual) residual = {};
  program_.scratch_bytes = std::max(program_.scratch_bytes, runs->scratch_bytes);
  const Binding none{};
  const Binding work{.kind = BindingKind::Scratch};
  std::vector<std::uint32_t> push{x.desc.n,  runs->lines, runs->across, runs->width,
                                  runs->run, runs->runs,  x.desc.c};
  detail::put_f(push, std::get<lower::NormAttrs>(n.attrs).epsilon);
  const auto step = [&](std::uint32_t which, std::vector<Binding> bindings,
                        std::array<std::uint32_t, 3> groups) {
    emit(index, "net_instance_norm_f16",
         {which, scale->type, bias.type, has_bias ? 1U : 0U, tail.first_relu ? 1U : 0U,
          tail.residual ? 1U : 0U, tail.last_relu ? 1U : 0U},
         std::move(bindings), push, groups);
  };
  const std::array<std::uint32_t, 3> by_run{runs->runs, x.desc.n, 1};
  if (runs->runs == 1) {
    step(3, {x.binding, scale->binding, bias.binding, residual.binding, to.binding, work}, by_run);
  } else {
    step(0, {x.binding, none, none, none, none, work}, by_run);
    step(1, {x.binding, scale->binding, bias.binding, none, none, work},
         {detail::div_up(std::uint64_t{x.desc.n} * x.desc.cp, std::uint64_t{256}), 1, 1});
    step(2, {x.binding, none, none, residual.binding, to.binding, work}, by_run);
  }
  absorb(index, tail.nodes);
  return true;
}

}  // namespace kirari::gpu::vk::net
