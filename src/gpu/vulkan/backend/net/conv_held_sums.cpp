// The held_sums variant of a float16 Conv; the contract is in conv_held_sums.h.
#include "gpu/vulkan/backend/net/conv_held_sums.h"

#include <algorithm>
#include <string>
#include <utility>
#include <variant>

#include "gpu/vulkan/backend/device/matrix_lanes.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/matrix_lanes.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

constexpr std::uint32_t kTaps = 9;

// 3 × 3, of stride 1 or 2, with one row and one column of zeros before the image.
bool suits_kernel(const Window& w) {
  return w.kh == 3 && w.kw == 3 && w.sh == w.sw && w.sh <= 2 && w.dh == 1 && w.dw == 1 && w.pt == 1 &&
         w.pl == 1;
}

// The Conv, its settings left out; nothing if the kernel does not make it.
std::optional<HeldSumsShape> held_sums_layer(const lower::Graph& graph, const lower::Node& node) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (node.op != lower::OpKind::Conv || attrs == nullptr || attrs->group != 1 || attrs->in_slope != 1.0F ||
      constant_input(graph, node, lower::kConvW) == nullptr)
    return std::nullopt;
  const lower::Epilogue& e = attrs->epilogue;
  if (e.gate || e.space > 1 || e.act == lower::Activation::PRelu ||
      (e.residual && node.inputs[lower::kConvResidual] != node.inputs[lower::kConvX]))
    return std::nullopt;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  const auto suits = [](const lower::Tensor& t) {
    return t.known && t.dims.size() == 4 && t.type == lower::DataType::F16 &&
           t.layout == lower::Layout::Nhwc16;
  };
  if (!suits(x) || !suits(y) || y.dims[1] % kMatrixSide != 0 || (e.residual && x.dims != y.dims))
    return std::nullopt;
  const auto win = conv_window(graph, node);
  if (!win || !suits_kernel(*win)) return std::nullopt;
  const auto images = static_cast<std::uint32_t>(y.dims[0]);
  const auto height = static_cast<std::uint32_t>(y.dims[2]);
  const auto width = static_cast<std::uint32_t>(y.dims[3]);
  return HeldSumsShape{.cin = div_up(static_cast<std::uint32_t>(x.dims[1]), kMatrixSide) * kMatrixSide,
                       .cout = static_cast<std::uint32_t>(y.dims[1]),
                       .stride = win->sh,
                       .height = height,
                       .rows = images * div_up(width, kMatrixSide) * height};
}

}  // namespace

// The shared arrays of the kernel: the window of rows, then the counts.
std::uint32_t HeldSumsShape::shared_bytes() const {
  constexpr std::uint32_t kPack = 16;    // bytes of a uvec4
  constexpr std::uint32_t kCounts = 64;  // bytes
  const std::uint32_t extra = 3 - stride;
  const std::uint32_t taken = group_rows();
  const std::uint32_t window = (stride * taken) + extra + (extra * ((taken + height - 2) / height));
  const std::uint32_t row = ((16 * stride) + extra) * ((2 * slots * depth) + 1);
  return (window * row * kPack) + kCounts;
}

HeldSumsShape held_sums_cut(HeldSumsShape s, std::uint32_t units, const Target& target) {
  constexpr std::uint32_t kMostRows = 20;  // more, and their sums leave no registers to the weights
  const auto fits = [&] {
    return s.subgroups() * kLanes <= target.max_workgroup_invocations &&
           s.shared_bytes() <= target.max_shared_memory;
  };
  s.movers = 2;
  for (s.shares = 2; s.shares <= 4; ++s.shares) {
    if (s.cout / kMatrixSide % s.shares != 0) continue;
    s.groups = std::clamp(units / s.splits(), 1U, s.rows);
    // A row for each subgroup: its products are short, two steps in one halve the times that it waits.
    s.depth = s.stride == 1 && s.group_rows() <= 4 && s.cin / kMatrixSide % 2 == 0 ? 2 : 1;
    s.team = s.depth == 2 ? 1 : 2;
    s.slots = 2;
    if (s.group_rows() > kMostRows || !fits()) continue;
    // More slots where there is room: at stride 1, whose products last longer than their inputs take.
    while (s.stride == 1 && s.depth == 1 && s.slots < 4) {
      ++s.slots;
      if (fits()) continue;
      --s.slots;
      break;
    }
    return s;
  }
  s.groups = 0;
  return s;
}

std::optional<KernelChoice> held_sums_choice(const lower::Graph& graph, const lower::Node& node,
                                             const Target& target) {
  const auto layer = held_sums_layer(graph, node);
  if (!layer) return std::nullopt;
  const HeldSumsShape s = held_sums_cut(*layer, target.compute_units, target);
  if (s.groups == 0) return std::nullopt;
  return KernelChoice{.variant = std::string(kHeldSums),
                      .tuning = {s.shares, s.slots, s.team, s.movers, s.depth, s.groups}};
}

void add_held_sums_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                              std::vector<KernelChoice>& out) {
  if (!target.matrix_resident || !target.matrix_lanes || target.compute_units == 0) return;
  if (auto choice = held_sums_choice(graph, node, target)) out.push_back(std::move(*choice));
}

std::vector<std::byte> held_sums_weights(const lower::Tensor& weights) {
  const auto outputs = static_cast<std::size_t>(weights.dims[0]);
  const auto inputs = static_cast<std::size_t>(weights.dims[1]);
  std::vector<float> out;
  out.reserve(outputs * inputs * kTaps);
  const auto add_tile = [&](std::size_t output, std::size_t input, std::size_t tap) {
    for (std::size_t lane = 0; lane < kMatrixLanes; ++lane)
      for (std::size_t e = 0; e < kLaneHalves; ++e) {
        const MatrixPlace at = place_in_b(lane, e);
        const std::size_t from = input + at.row;
        const std::size_t pair = ((output + channel_in_row(at.column)) * inputs) + from;
        out.push_back(from < inputs ? weights.value.f[(pair * kTaps) + tap] : 0.0F);
      }
  };
  for (std::size_t output = 0; output < outputs; output += kMatrixSide)
    for (std::size_t input = 0; input < inputs; input += kMatrixSide)
      for (std::size_t tap = 0; tap < kTaps; ++tap) add_tile(output, input, tap);
  return half_floats(out);
}

}  // namespace detail

std::expected<void, Refusal> Lowerer::conv_held_sums(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  auto layer = detail::held_sums_layer(graph_, n);
  if (!layer || choice.tuning.size() != 6)
    return detail::refuse_node(RefusalCode::InputMismatch, n, "held_sums does not suit this layer");
  detail::HeldSumsShape& s = *layer;
  s.shares = choice.tuning[0];
  s.slots = choice.tuning[1];
  s.team = choice.tuning[2];
  s.movers = choice.tuning[3];
  s.depth = choice.tuning[4];
  s.groups = choice.tuning[5];
  const lower::ConvAttrs& attrs = std::get<lower::ConvAttrs>(n.attrs);
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  detail::ConvConstants e;
  if (const auto residual = conv_residual(n, attrs.epilogue, e); !residual)
    return std::unexpected(residual.error());
  std::vector<std::uint32_t> constants =
      detail::conv_constants(x->desc, x->type, y->desc, y->type, *win, 1, e);
  constants.insert(constants.end(), {s.shares, s.subgroups() * detail::kLanes, s.group_rows(), s.slots,
                                     s.team, e.residual, s.depth, s.groups});
  const Binding w{.kind = BindingKind::Blob,
                  .index = add_blob(detail::held_sums_weights(*constant_input(graph_, n, lower::kConvW)))};
  const Binding b{.kind = BindingKind::Blob,
                  .index = add_blob(channel_floats(constant_input(graph_, n, lower::kConvB), s.cout))};
  const MatrixForm form = detail::lane_form(target_);
  emit(index, matrix_shader("net_conv_held_sums_f16", form), std::move(constants),
       {x->binding, w, b, y->binding}, {}, {s.groups, s.splits(), 1});
  if (target_.subgroup_size != detail::kLanes)
    program_.dispatches.back().subgroup = matrix_form_subgroup(form);
  return {};
}

}  // namespace kirari::gpu::vk::net
