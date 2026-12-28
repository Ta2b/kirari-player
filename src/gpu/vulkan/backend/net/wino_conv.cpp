// What the Winograd variants with tiles of four rows share; the contract is in wino_conv.h.
#include "gpu/vulkan/backend/net/wino_conv.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <numbers>
#include <string>
#include <utility>
#include <variant>

#include "gpu/vulkan/backend/net/conv_gate.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "kernels/ref/half.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

bool plain_3x3(const Window& win) {
  return win.kh == 3 && win.kw == 3 && win.sh == 1 && win.sw == 1 && win.dh == 1 && win.dw == 1;
}

// Three taps at the points of four outputs, or of two. The divisor of a point: twice its square times the
// distance to the other square.
std::array<double, 6> at_points(double g0, double g1, double g2, std::uint32_t outputs) {
  if (outputs == 2) return {g0, g2, (g0 + g1 + g2) / 2.0, (g0 - g1 + g2) / 2.0, 0.0, 0.0};
  constexpr double kSmall = 1.0 / std::numbers::sqrt2;
  constexpr double kLarge = std::numbers::sqrt2;
  return {g0,
          g2,
          (g0 + (kSmall * g1) + (0.5 * g2)) / -1.5,
          (g0 - (kSmall * g1) + (0.5 * g2)) / -1.5,
          (g0 + (kLarge * g1) + (2.0 * g2)) / 6.0,
          (g0 - (kLarge * g1) + (2.0 * g2)) / 6.0};
}

}  // namespace

bool WinoLayer::covered_by(std::uint32_t rows, std::uint32_t columns) const {
  return div_up(width, columns) <= kMaxGroups && div_up(height, rows) <= kMaxGroups && images <= kMaxGroups;
}

std::optional<WinoLayer> wino_layer(const lower::Graph& graph, const lower::Node& node) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (node.op != lower::OpKind::Conv || attrs == nullptr || attrs->group != 1 || attrs->epilogue.gate ||
      constant_input(graph, node, lower::kConvW) == nullptr)
    return std::nullopt;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (!x.known || !y.known || x.dims.size() != 4 || y.dims.size() != 4 || x.type != lower::DataType::F16 ||
      x.layout != lower::Layout::Nhwc16)
    return std::nullopt;
  const auto win = conv_window(graph, node);
  if (!win || !plain_3x3(*win)) return std::nullopt;
  const lower::Dims result = lower::conv_result_dims(y.dims, attrs->epilogue);
  return WinoLayer{.cin = static_cast<std::uint32_t>(x.dims[1]),
                   .cout = static_cast<std::uint32_t>(result[1]),
                   .images = static_cast<std::uint32_t>(result[0]),
                   .height = static_cast<std::uint32_t>(result[2]),
                   .width = static_cast<std::uint32_t>(result[3])};
}

WinoPoints wino_points(const lower::Tensor& w, std::uint32_t output, std::uint32_t input,
                       std::uint32_t columns) {
  const auto cin = static_cast<std::size_t>(w.dims[1]);
  const auto tap = [&](std::uint32_t ky, std::uint32_t kx) {
    return double{w.value.f[((((output * cin) + input) * 3) + ky) * 3 + kx]};
  };
  std::array<std::array<double, 6>, 3> rows{};
  for (std::uint32_t ky = 0; ky < 3; ++ky) rows[ky] = at_points(tap(ky, 0), tap(ky, 1), tap(ky, 2), columns);
  WinoPoints out{};
  for (std::uint32_t p = 0; p < columns + 2; ++p) {
    const std::array<double, 6> points = at_points(rows[0][p], rows[1][p], rows[2][p], kWinoRows);
    for (std::uint32_t r = 0; r < kWinoRowPoints; ++r)
      out[r][p] = kernels::ref::float_to_half(static_cast<float>(points[r]));
  }
  return out;
}

}  // namespace detail

// --- Lowering ---

std::expected<detail::WinoConv, Refusal> Lowerer::wino_conv(std::size_t index, bool gate_fits,
                                                            const std::array<std::uint32_t, 4>& settings) {
  const lower::Node& n = graph_.nodes[index];
  const auto& attrs = std::get<lower::ConvAttrs>(n.attrs);
  detail::WinoConv out{.w = constant_input(graph_, n, lower::kConvW),
                       .biases = {constant_input(graph_, n, lower::kConvB)}};
  // Alone, to be timed, the layer keeps its own output: fused in lower() only.
  if (fuse_ && gate_fits) out.gate = detail::packed_gate(graph_, index, aliases_);
  const lower::Node* g = out.gate ? &graph_.nodes[*out.gate] : nullptr;
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(g != nullptr ? g->outputs[0] : n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  detail::ConvConstants e;
  auto residual = conv_residual(n, attrs.epilogue, e);
  if (residual && g != nullptr) residual = gate_residual(*g, e);
  if (!residual) return std::unexpected(residual.error());
  out.outputs = detail::result_desc(y->desc, attrs.epilogue);
  const auto slope = prelu_slope(n, attrs.epilogue, out.outputs.c);
  if (!slope) return std::unexpected(slope.error());
  out.x = x->binding;
  out.y = y->binding;
  out.residual = *residual;
  out.slope = *slope;
  out.constants = detail::conv_constants(x->desc, x->type, out.outputs, y->type, *win, 1, e);
  const auto to_constants = std::back_inserter(out.constants);
  std::ranges::copy_n(settings.begin(), 3, to_constants);
  std::ranges::copy(detail::space_constants(attrs.epilogue), to_constants);
  out.constants.push_back(settings.back());
  if (g == nullptr) {
    out.constants.resize(out.constants.size() + 5, 0U);
    return out;
  }
  std::ranges::copy(detail::gate_constants(*g), to_constants);
  out.w1 = constant_input(graph_, *g, lower::kConvW);
  out.biases.push_back(constant_input(graph_, *g, lower::kConvB));
  return out;
}

void Lowerer::emit_wino(std::size_t index, detail::WinoConv conv, std::string_view shader,
                        std::vector<std::byte> weights, std::vector<std::byte> biases,
                        std::vector<std::uint32_t> push, const std::array<std::uint32_t, 3>& groups) {
  const Binding w{.kind = BindingKind::Blob, .index = add_blob(std::move(weights))};
  const Binding b{.kind = BindingKind::Blob, .index = add_blob(std::move(biases))};
  emit(index, std::string(shader), std::move(conv.constants),
       {conv.x, w, b, conv.slope, conv.residual, conv.y}, std::move(push), groups);
  if (conv.gate) absorb(index, std::array{*conv.gate});
}

}  // namespace kirari::gpu::vk::net
