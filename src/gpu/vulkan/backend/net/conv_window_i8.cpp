// Lowering and weight packing for net_conv_window_i8.comp.
#include "gpu/vulkan/backend/net/conv_window_i8.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <format>
#include <vector>

#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

std::uint32_t act_code(lower::Activation act) {
  switch (act) {
    case lower::Activation::Relu:
      return 1U;
    case lower::Activation::LeakyRelu:
      return 2U;
    case lower::Activation::PRelu:
      return 3U;
    case lower::Activation::Sigmoid:
      return 4U;
    case lower::Activation::Tanh:
      return 5U;
    case lower::Activation::Clip:
      return 6U;
    default:
      return 0U;
  }
}

}  // namespace

bool window_i8_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target,
                        bool emulated) {
  if (node.op != lower::OpKind::Conv) return false;
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (attrs == nullptr || !(attrs->in_scale > 0.0F) || attrs->group != 1) return false;
  if (attrs->epilogue.residual || attrs->epilogue.gate || attrs->epilogue.space != 0 ||
      attrs->epilogue.act == lower::Activation::PRelu || attrs->in_slope != 1.0F)
    return false;
  if (!emulated && !target.matrix_i8_columns) return false;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (!x.known || !y.known || x.dims.size() != 4 || y.dims.size() != 4) return false;
  if (x.type != lower::DataType::I8 || x.layout != lower::Layout::Nhwc16 ||
      y.layout != lower::Layout::Nhwc16)
    return false;
  if (y.type != lower::DataType::I8 && y.type != lower::DataType::F16) return false;
  if (x.dims[1] % 16 != 0 || y.dims[1] % 16 != 0) return false;
  return constant_input(graph, node, lower::kConvW) != nullptr;
}

bool window_i8_f16_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target) {
  if (!target.matrix_i8_columns || !target.matrix_columns_held) return false;
  if (node.op != lower::OpKind::Conv) return false;
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (attrs == nullptr || attrs->group != 1) return false;
  if (attrs->epilogue.gate || attrs->epilogue.space != 0 || attrs->in_slope != 1.0F) return false;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (!x.known || !y.known || x.dims.size() != 4 || y.dims.size() != 4) return false;
  if (x.type != lower::DataType::F16 || y.type != lower::DataType::F16) return false;
  if (x.layout != lower::Layout::Nhwc16 || y.layout != lower::Layout::Nhwc16) return false;
  if (x.dims[1] < 64 || y.dims[1] < 64 || x.dims[1] % 16 != 0 || y.dims[1] % 16 != 0) return false;
  if (attrs->epilogue.residual) {
    if (node.inputs.size() <= lower::kConvResidual) return false;
    const lower::Tensor& r = graph.tensors[node.inputs[lower::kConvResidual]];
    if (!r.known || r.type != lower::DataType::F16 || r.layout != lower::Layout::Nhwc16 || r.dims != y.dims)
      return false;
  }
  if (attrs->epilogue.act == lower::Activation::PRelu &&
      constant_input(graph, node, lower::kConvSlope) == nullptr)
    return false;
  return constant_input(graph, node, lower::kConvW) != nullptr;
}

bool dot4_i8_f16_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target) {
  if (!target.integer_dot_product) return false;
  if (node.op != lower::OpKind::Conv) return false;
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (attrs == nullptr || attrs->group != 1) return false;
  if (attrs->epilogue.gate || attrs->epilogue.space != 0 || attrs->in_slope != 1.0F) return false;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (!x.known || !y.known || x.dims.size() != 4 || y.dims.size() != 4) return false;
  if (x.type != lower::DataType::F16 || y.type != lower::DataType::F16) return false;
  if (x.layout != lower::Layout::Nhwc16 || y.layout != lower::Layout::Nhwc16) return false;
  if (x.dims[1] < 32 || y.dims[1] < 32 || x.dims[1] % 16 != 0 || y.dims[1] % 16 != 0) return false;
  if (attrs->epilogue.residual) {
    if (node.inputs.size() <= lower::kConvResidual) return false;
    const lower::Tensor& r = graph.tensors[node.inputs[lower::kConvResidual]];
    if (!r.known || r.type != lower::DataType::F16 || r.layout != lower::Layout::Nhwc16 || r.dims != y.dims)
      return false;
  }
  if (attrs->epilogue.act == lower::Activation::PRelu &&
      constant_input(graph, node, lower::kConvSlope) == nullptr)
    return false;
  return constant_input(graph, node, lower::kConvW) != nullptr;
}

WindowI8Weights window_i8_weights(const lower::Tensor& w, float in_scale) {
  const auto cout = static_cast<std::size_t>(w.dims[0]);
  const auto cin = static_cast<std::size_t>(w.dims[1]);
  const auto kh = static_cast<std::size_t>(w.dims[2]);
  const auto kw = static_cast<std::size_t>(w.dims[3]);
  const std::size_t taps = kh * kw;
  const std::size_t tiles_o = cout / 16;
  const std::size_t tiles_c = cin / 16;

  std::vector<float> eff_scales(cout, 0.0F);
  std::vector<float> inv_scales(cout, 0.0F);
  for (std::size_t oc = 0; oc < cout; ++oc) {
    float max_abs = 1.0F / 256.0F;
    const std::size_t base = oc * cin * taps;
    for (std::size_t k = 0; k < cin * taps; ++k) max_abs = std::max(max_abs, std::abs(w.value.f[base + k]));
    const float w_scale = max_abs / 127.0F;
    eff_scales[oc] = in_scale * w_scale;
    inv_scales[oc] = 127.0F / max_abs;
  }

  std::vector<std::byte> bytes(tiles_o * tiles_c * taps * 256, std::byte{0});
  for (std::size_t ot = 0; ot < tiles_o; ++ot) {
    for (std::size_t ic = 0; ic < tiles_c; ++ic) {
      for (std::size_t t = 0; t < taps; ++t) {
        const std::size_t dst_tile = ((ot * tiles_c + ic) * taps + t) * 256;
        for (std::size_t r = 0; r < 16; ++r) {
          const std::size_t oc = ot * 16 + r;
          const float inv = inv_scales[oc];
          for (std::size_t c = 0; c < 16; ++c) {
            const std::size_t src = (oc * cin + ic * 16 + c) * taps + t;
            const auto q = static_cast<std::int8_t>(
                std::clamp<int>(static_cast<int>(std::lround(w.value.f[src] * inv)), -127, 127));
            bytes[dst_tile + r * 16 + c] = static_cast<std::byte>(q);
          }
        }
      }
    }
  }

  std::vector<std::byte> scale_bytes(cout * sizeof(float));
  std::memcpy(scale_bytes.data(), eff_scales.data(), scale_bytes.size());
  return {.bytes = std::move(bytes), .eff_scales = std::move(scale_bytes)};
}

}  // namespace detail

std::expected<void, Refusal> Lowerer::conv_window_i8(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  if (!detail::window_i8_eligible(graph_, n, target_, /*emulated=*/true))
    return detail::refuse_node(RefusalCode::FeatureUnavailable, n, "window_i8 does not suit this layer");
  const auto* attrs = std::get_if<lower::ConvAttrs>(&n.attrs);
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  const lower::Tensor* weights = constant_input(graph_, n, lower::kConvW);
  detail::WindowI8Weights packed = detail::window_i8_weights(*weights, attrs->in_scale);
  const Binding w_bind{.kind = BindingKind::Blob, .index = add_blob(std::move(packed.bytes))};
  const Binding s_bind{.kind = BindingKind::Blob, .index = add_blob(std::move(packed.eff_scales))};
  const Binding b_bind{.kind = BindingKind::Blob,
                       .index = add_blob(channel_floats(constant_input(graph_, n, lower::kConvB), y->desc.c))};
  const std::uint32_t out_i8 = y->type == 2U ? 1U : 0U;
  const std::uint32_t held = target_.matrix_columns_held ? 1U : 0U;
  const std::uint32_t tiles_o = y->desc.c / 16U;
  const std::vector<std::uint32_t> constants{
      x->desc.h,
      x->desc.w,
      y->desc.h,
      y->desc.w,
      x->desc.c,
      y->desc.c,
      win->kh,
      win->kw,
      win->sh,
      win->sw,
      win->dh,
      win->dw,
      win->pt,
      win->pl,
      detail::act_code(attrs->epilogue.act),
      std::bit_cast<std::uint32_t>(attrs->epilogue.alpha),
      std::bit_cast<std::uint32_t>(attrs->epilogue.lo),
      std::bit_cast<std::uint32_t>(attrs->epilogue.hi),
      out_i8,
      held};
  const float inv_out = out_i8 == 1U ? (1.0F / attrs->out_scale) : 0.0F;
  const std::vector<std::uint32_t> push{std::bit_cast<std::uint32_t>(inv_out)};
  const std::array<std::uint32_t, 3> groups{detail::div_up(y->desc.w, 16U), y->desc.h, x->desc.n * tiles_o};
  emit(index, "net_conv_window_i8", constants, {x->binding, w_bind, s_bind, b_bind, y->binding}, push,
       groups);
  if (target_.subgroup_size != 32U) program_.dispatches.back().subgroup = 32U;
  return {};
}

std::expected<void, Refusal> Lowerer::conv_window_i8_f16(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  if (!detail::window_i8_f16_eligible(graph_, n, target_))
    return detail::refuse_node(RefusalCode::FeatureUnavailable, n, "window_i8_f16 does not suit this layer");
  const auto* attrs = std::get_if<lower::ConvAttrs>(&n.attrs);
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  Binding res_bind{};
  if (attrs->epilogue.residual) {
    auto r = bind(n.inputs[lower::kConvResidual]);
    if (!r) return std::unexpected(r.error());
    res_bind = r->binding;
  }
  Binding slope_bind{};
  if (attrs->epilogue.act == lower::Activation::PRelu) {
    slope_bind = {.kind = BindingKind::Blob,
                  .index = add_blob(channel_floats(constant_input(graph_, n, lower::kConvSlope), y->desc.c))};
  }
  const lower::Tensor* weights = constant_input(graph_, n, lower::kConvW);
  detail::WindowI8Weights packed = detail::window_i8_weights(*weights, 1.0F);
  const Binding w_bind{.kind = BindingKind::Blob, .index = add_blob(std::move(packed.bytes))};
  const Binding s_bind{.kind = BindingKind::Blob, .index = add_blob(std::move(packed.eff_scales))};
  const Binding b_bind{.kind = BindingKind::Blob,
                       .index = add_blob(channel_floats(constant_input(graph_, n, lower::kConvB), y->desc.c))};
  const std::uint32_t tiles_o = y->desc.c / 16U;
  const std::vector<std::uint32_t> constants{
      x->desc.h,
      x->desc.w,
      y->desc.h,
      y->desc.w,
      x->desc.c,
      y->desc.c,
      win->kh,
      win->kw,
      win->sh,
      win->sw,
      win->dh,
      win->dw,
      win->pt,
      win->pl,
      detail::act_code(attrs->epilogue.act),
      std::bit_cast<std::uint32_t>(attrs->epilogue.alpha),
      std::bit_cast<std::uint32_t>(attrs->epilogue.lo),
      std::bit_cast<std::uint32_t>(attrs->epilogue.hi),
      attrs->epilogue.residual ? 1U : 0U};
  const std::array<std::uint32_t, 3> groups{detail::div_up(y->desc.w, 16U), y->desc.h,
                                            x->desc.n * detail::div_up(tiles_o, 2U)};
  emit(index, "net_conv_window_i8_f16", constants,
       {x->binding, w_bind, s_bind, b_bind, y->binding, res_bind, slope_bind}, {}, groups);
  if (target_.subgroup_size != 32U) program_.dispatches.back().subgroup = 32U;
  return {};
}

std::expected<void, Refusal> Lowerer::conv_dot4_i8_f16(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  if (!detail::dot4_i8_f16_eligible(graph_, n, target_))
    return detail::refuse_node(RefusalCode::FeatureUnavailable, n, "dot4_i8_f16 does not suit this layer");
  const auto* attrs = std::get_if<lower::ConvAttrs>(&n.attrs);
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  Binding res_bind{};
  if (attrs->epilogue.residual) {
    auto r = bind(n.inputs[lower::kConvResidual]);
    if (!r) return std::unexpected(r.error());
    res_bind = r->binding;
  }
  Binding slope_bind{};
  if (attrs->epilogue.act == lower::Activation::PRelu) {
    slope_bind = {.kind = BindingKind::Blob,
                  .index = add_blob(channel_floats(constant_input(graph_, n, lower::kConvSlope), y->desc.c))};
  }
  const lower::Tensor* weights = constant_input(graph_, n, lower::kConvW);
  detail::WindowI8Weights packed = detail::window_i8_weights(*weights, 1.0F);
  const Binding w_bind{.kind = BindingKind::Blob, .index = add_blob(std::move(packed.bytes))};
  const Binding s_bind{.kind = BindingKind::Blob, .index = add_blob(std::move(packed.eff_scales))};
  const Binding b_bind{.kind = BindingKind::Blob,
                       .index = add_blob(channel_floats(constant_input(graph_, n, lower::kConvB), y->desc.c))};
  const std::uint32_t tiles_o = y->desc.c / 16U;
  const std::vector<std::uint32_t> constants{
      x->desc.h,
      x->desc.w,
      y->desc.h,
      y->desc.w,
      x->desc.c,
      y->desc.c,
      win->kh,
      win->kw,
      win->sh,
      win->sw,
      win->dh,
      win->dw,
      win->pt,
      win->pl,
      detail::act_code(attrs->epilogue.act),
      std::bit_cast<std::uint32_t>(attrs->epilogue.alpha),
      std::bit_cast<std::uint32_t>(attrs->epilogue.lo),
      std::bit_cast<std::uint32_t>(attrs->epilogue.hi),
      attrs->epilogue.residual ? 1U : 0U};
  const std::array<std::uint32_t, 3> groups{detail::div_up(y->desc.w, 16U), y->desc.h,
                                            x->desc.n * detail::div_up(tiles_o, 2U)};
  emit(index, "net_conv_dot4_i8_f16", constants,
       {x->binding, w_bind, s_bind, b_bind, y->binding, res_bind, slope_bind}, {}, groups);
  return {};
}

}  // namespace kirari::gpu::vk::net
