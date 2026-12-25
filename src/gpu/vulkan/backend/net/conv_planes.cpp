// The "planes" variant of a Conv; the contract is in conv_planes.h.
#include "gpu/vulkan/backend/net/conv_planes.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <variant>

#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace detail {

bool planes_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (node.op != lower::OpKind::Conv || attrs == nullptr || attrs->group != 1 || !target.f16_math ||
      !target.f16_storage || constant_input(graph, node, lower::kConvW) == nullptr)
    return false;
  const lower::Epilogue& e = attrs->epilogue;
  if (e.residual || e.gate || e.space > 1) return false;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (!x.known || !y.known || x.dims.size() != 4 || y.dims.size() != 4 || x.type != lower::DataType::F16 ||
      y.type != lower::DataType::F16 || x.layout != lower::Layout::Nchw ||
      y.layout != lower::Layout::Nhwc16 || y.dims[1] % 16 != 0)
    return false;
  const auto win = conv_window(graph, node);
  return win && win->dh == 1 && win->dw == 1;
}

void add_planes_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                           std::vector<KernelChoice>& out) {
  if (!planes_eligible(graph, node, target)) return;
  constexpr std::uint32_t kLanes = 64;
  if (kLanes > target.max_workgroup_invocations) return;
  // 64 sums an invocation, which an Intel Gen12 does not hold (Target::direct_two_pixels), then 32.
  for (const auto& [pixels, quads] : {std::array{8U, 2U}, std::array{4U, 4U}, std::array{4U, 2U}})
    if (!target.direct_two_pixels || pixels * quads <= 8)
      out.push_back({.variant = std::string(kPlanes), .tuning = {pixels, quads, kLanes}});
}

}  // namespace detail

std::expected<void, Refusal> Lowerer::conv_planes(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  if (choice.tuning.size() != 3)
    return detail::refuse_node(RefusalCode::InputMismatch, n, "incomplete planes tuning");
  const std::uint32_t pixels = choice.tuning[0], quads = choice.tuning[1], lanes = choice.tuning[2];
  if (pixels == 0 || pixels > 8 || pixels % 4 != 0 || (quads != 2 && quads != 4) || lanes == 0 ||
      lanes > target_.max_workgroup_invocations)
    return detail::refuse_node(RefusalCode::InputMismatch, n, "planes tuning out of bounds");
  if (!detail::planes_eligible(graph_, n, target_))
    return detail::refuse_node(RefusalCode::FeatureUnavailable, n, "planes: float16 Nchw to Nhwc16 only");
  const lower::Epilogue& epilogue = std::get<lower::ConvAttrs>(n.attrs).epilogue;
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  const Desc4& to = y->desc;
  const std::array<std::uint32_t, 3> groups{to.c / (4 * quads),
                                            detail::div_up(detail::div_up(to.w, pixels) * to.h, lanes), to.n};
  if (std::ranges::max(groups) > detail::kMaxGroups)
    return detail::refuse_node(RefusalCode::ShapeInvalid, n, "planes: too many groups");

  detail::ConvConstants e;
  const auto residual = conv_residual(n, epilogue, e);
  if (!residual) return std::unexpected(residual.error());
  const auto slope = prelu_slope(n, epilogue, to.c);
  if (!slope) return std::unexpected(slope.error());
  // Constants 30 to 32: PIX, the invocations of a group, QUADS.
  std::vector<std::uint32_t> constants = detail::conv_constants(x->desc, x->type, to, y->type, *win, 1, e);
  for (const std::uint32_t c : {pixels, lanes, quads}) constants.push_back(c);
  const Binding w{.kind = BindingKind::Blob,
                  .index = add_blob(
                      conv_weights(*constant_input(graph_, n, lower::kConvW), 1, 4 * quads, BlobType::F32))};
  const Binding b{.kind = BindingKind::Blob,
                  .index = add_blob(channel_floats(constant_input(graph_, n, lower::kConvB), to.c))};
  emit(index, "net_conv_planes_f16", std::move(constants), {x->binding, w, b, *slope, *residual, y->binding},
       {}, groups);
  return {};
}

}  // namespace kirari::gpu::vk::net
