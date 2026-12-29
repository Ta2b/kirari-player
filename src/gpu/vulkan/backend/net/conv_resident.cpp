// The resident variants of a float16 Conv; the contract is in conv_resident.h.
#include "gpu/vulkan/backend/net/conv_resident.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <utility>
#include <variant>

#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "kernels/ref/half.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace detail {

// --- Shape ---

std::uint32_t ResidentShape::packs() const {
  return div_up(div_up(cin, 16U), lanes / 32);
}
std::uint32_t ResidentShape::own() const {
  return packs() / 2;
}
std::uint32_t ResidentShape::odd() const {
  return packs() % 2;
}
std::uint32_t ResidentShape::wide() const {
  return own() / 2;
}
std::uint32_t ResidentShape::own_words() const {
  return (wino ? 4 : kh) * kw * 8 * own();
}
std::uint32_t ResidentShape::out_words() const {
  return own_words() + ((wino ? 2 : kh) * kw * 8 * odd());
}
std::uint32_t ResidentShape::words() const {
  return outs * out_words();
}
std::uint32_t ResidentShape::groups() const {
  return div_up(cout, outs * 16);
}

std::uint32_t resident_max_words(std::uint32_t lanes, bool few) {
  if (few) return 48;
  return lanes == 32 ? 192 : 96;
}

std::uint32_t resident_lanes(const Target& target) {
  for (const std::uint32_t lanes : {32U, 64U})
    if (target.subgroup_min != 0 && target.subgroup_min <= lanes && lanes <= target.subgroup_max &&
        lanes <= target.max_workgroup_invocations)
      return lanes;
  return 0;
}

namespace {

// 1 or 3 rows and columns, stride and dilation 1; Winograd: 3 × 3.
bool window_suits(const Window& win, bool wino) {
  const auto side = [](std::uint32_t k) { return k == 1 || k == 3; };
  const bool plain = win.sh == 1 && win.sw == 1 && win.dh == 1 && win.dw == 1;
  return plain && side(win.kh) && side(win.kw) && (!wino || win.kh * win.kw == 9);
}

}  // namespace

std::optional<ResidentShape> resident_shape(const lower::Graph& graph, const lower::Node& node,
                                            const Target& target, bool wino, std::uint32_t outs) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  const std::uint32_t lanes = resident_lanes(target);
  if (node.op != lower::OpKind::Conv || attrs == nullptr || !target.resident || lanes == 0 ||
      attrs->group != 1 || constant_input(graph, node, lower::kConvW) == nullptr)
    return std::nullopt;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (!x.known || !y.known || x.dims.size() != 4 || y.dims.size() != 4 || x.type != lower::DataType::F16 ||
      x.layout != lower::Layout::Nhwc16)
    return std::nullopt;
  const auto win = conv_window(graph, node);
  if (!win || !window_suits(*win, wino)) return std::nullopt;
  const ResidentShape shape{
      .kh = win->kh,
      .kw = win->kw,
      .cin = static_cast<std::uint32_t>(x.dims[1]),
      .cout = static_cast<std::uint32_t>(lower::conv_result_dims(y.dims, attrs->epilogue)[1]),
      .wino = wino,
      .lanes = lanes,
      .outs = outs};
  if (outs == 0 || outs > div_up(shape.cout, 16U) ||
      shape.words() > resident_max_words(lanes, target.few_registers))
    return std::nullopt;
  return shape;
}

// --- Candidates ---

namespace {

// Output columns of a group: about 120, over which the reading of the weights spreads (two columns of
// activations out of a hundred), fewer when the grid would not fill the largest cards (512 groups), down to
// 16.
std::uint32_t strip_columns(std::uint32_t width, std::uint64_t groups_per_strip) {
  constexpr std::uint32_t kColumns = 120;
  constexpr std::uint32_t kMinColumns = 16;
  constexpr std::uint64_t kGroups = 512;
  const std::uint32_t by_width = std::max(1U, (width + (kColumns / 2)) / kColumns);
  const std::uint32_t by_fill = div_up(kGroups, std::max<std::uint64_t>(1, groups_per_strip));
  const std::uint32_t strips = std::max(by_width, std::min(by_fill, std::max(1U, width / kMinColumns)));
  return div_up(width, strips);
}

}  // namespace

void add_resident_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                             std::vector<KernelChoice>& out) {
  std::vector<std::string_view> forms;
  if (target.f16_dot2) forms.push_back(kResident);
  if (target.f16_math) forms.push_back(kResidentPacked);
  if (!target.resident || forms.empty()) return;
  for (const bool wino : {true, false}) {
    // The most output packs that the registers hold: the inputs are then read once for all of them.
    std::optional<ResidentShape> shape;
    for (const std::uint32_t outs : {4U, 2U, 1U}) {
      shape = resident_shape(graph, node, target, wino, outs);
      if (shape) break;
    }
    if (!shape) continue;
    const auto& attrs = std::get<lower::ConvAttrs>(node.attrs);
    const lower::Dims result = lower::conv_result_dims(graph.tensors[node.outputs[0]].dims, attrs.epilogue);
    const auto width = static_cast<std::uint32_t>(result[3]);
    const std::uint64_t rows =
        static_cast<std::uint64_t>(result[0]) * div_up(static_cast<std::uint32_t>(result[2]), 2U);
    if (rows > kMaxGroups) continue;
    const std::uint32_t strip = strip_columns(width, rows * shape->groups());
    for (const std::uint32_t columns : {strip, div_up(strip, 2U)}) {
      if (div_up(width, columns) > kMaxGroups) continue;
      for (const std::string_view form : forms)
        out.push_back({.variant = std::string(form), .tuning = {wino ? 1U : 0U, shape->outs, columns}});
    }
  }
}

// --- Weights ---

std::vector<std::byte> resident_weights(const lower::Tensor& w, const ResidentShape& shape) {
  const std::uint32_t rows = shape.wino ? 4 : shape.kh;
  const std::uint32_t words = shape.words();
  std::vector<std::byte> out(std::size_t{shape.groups()} * words * shape.lanes * 4);
  // The weight of kernel row k (or point k) and column kx, as the row of lanes flip applies it.
  const auto weight = [&](std::uint32_t o, std::uint32_t i, std::uint32_t k, std::uint32_t kx,
                          std::uint32_t flip) -> float {
    if (o >= shape.cout || i >= shape.cin) return 0.0F;
    const auto g = [&](std::uint32_t ky) {
      return w.value.f[(((((std::size_t{o} * shape.cin) + i) * shape.kh) + ky) * shape.kw) + kx];
    };
    if (!shape.wino) return g(flip == 0 ? k : shape.kh - 1 - k);
    const std::array<float, 4> points{g(0), (g(0) + g(1) + g(2)) * 0.5F, (g(0) - g(1) + g(2)) * 0.5F, g(2)};
    if (flip == 0) return points[k];
    return k % 2 == 0 ? points[3 - k] : -points[3 - k];
  };
  for (std::uint32_t lane = 0; lane < shape.lanes; ++lane) {
    const std::uint32_t half = lane / 32;
    const std::uint32_t flip = (lane / 16) % 2;
    const std::uint32_t l = lane % 16;
    // Each chunk: its first word, its first pair of channels, its turns, its rows.
    const auto fill = [&](std::uint32_t base, std::uint32_t first, std::uint32_t turns, std::uint32_t count) {
      for (std::uint32_t at = 0; at < shape.groups() * shape.outs; ++at) {
        const std::uint32_t group = at / shape.outs;
        const std::uint32_t start = (at % shape.outs * shape.out_words()) + base;
        for (std::uint32_t i = 0; i < count * shape.kw * turns; ++i) {
          const std::uint32_t k = i / turns / shape.kw;
          const std::uint32_t kx = i / turns % shape.kw;
          const std::uint32_t pair = first + ((l + (i % turns)) % turns);
          const std::uint32_t word = start + i;
          const std::size_t place =
              ((((std::size_t{group} * (words / 4)) + (word / 4)) * shape.lanes) + lane) * 4 + (word % 4);
          for (std::uint32_t c = 0; c < 2; ++c) {
            const std::uint16_t bits =
                kernels::ref::float_to_half(weight((at * 16) + l, (pair * 2) + c, k, kx, flip));
            std::memcpy(out.data() + (place * 4) + (std::size_t{c} * 2), &bits, 2);
          }
        }
      }
    };
    const std::uint32_t packs = half * shape.packs();
    const std::uint32_t own = (packs + (flip * shape.own())) * 8;
    for (std::uint32_t c = 0; c < shape.wide(); ++c) fill(c * rows * shape.kw * 16, own + (c * 16), 16, rows);
    if (shape.own() % 2 == 1) fill(shape.wide() * rows * shape.kw * 16, own + (shape.wide() * 16), 8, rows);
    if (shape.odd() == 1)
      fill(shape.own_words(), (packs + (2 * shape.own())) * 8, 8, shape.wino ? 2 : shape.kh);
  }
  return out;
}

namespace {

std::string_view resident_shader(bool packed, bool glsl) {
  if (packed) return "net_conv_resident_f16p";
  return glsl ? "net_conv_resident_dot2g_f16" : "net_conv_resident_dot2_f16";
}

}  // namespace
}  // namespace detail

// --- Lowering ---

std::expected<void, Refusal> Lowerer::conv_resident(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  const bool packed = choice.variant == detail::kResidentPacked;
  if (choice.tuning.size() != 3 || choice.tuning[0] > 1 || choice.tuning[2] == 0)
    return detail::refuse_node(RefusalCode::InputMismatch, n, "incomplete resident tuning");
  const auto shape = detail::resident_shape(graph_, n, target_, choice.tuning[0] == 1, choice.tuning[1]);
  if (!shape || (packed ? !target_.f16_math : !target_.f16_dot2))
    return detail::refuse_node(RefusalCode::FeatureUnavailable, n,
                               "resident weights unavailable for this node");
  const std::uint32_t strip = choice.tuning[2];
  const auto& attrs = std::get<lower::ConvAttrs>(n.attrs);
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const Desc4 yc = detail::result_desc(y->desc, attrs.epilogue);
  const std::uint64_t rows = std::uint64_t{yc.n} * detail::div_up(yc.h, 2U);
  if (rows > detail::kMaxGroups || detail::div_up(yc.w, strip) > detail::kMaxGroups)
    return detail::refuse_node(RefusalCode::ShapeInvalid, n, "frame too large for the resident weights");
  const auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());

  detail::ConvConstants e;
  const auto residual = conv_residual(n, attrs.epilogue, e);
  if (!residual) return std::unexpected(residual.error());
  const auto slope = prelu_slope(n, attrs.epilogue, yc.c);
  if (!slope) return std::unexpected(slope.error());
  // Constants 30 to 35: WINO, LANES, OUTS, SPACE, SPACE_CRD, STRIP.
  std::vector<std::uint32_t> constants = detail::conv_constants(x->desc, x->type, yc, y->type, *win, 1, e);
  constants.push_back(choice.tuning[0]);
  constants.push_back(shape->lanes);
  constants.push_back(shape->outs);
  for (const std::uint32_t c : detail::space_constants(attrs.epilogue)) constants.push_back(c);
  constants.push_back(strip);
  const Binding w{
      .kind = BindingKind::Blob,
      .index = add_blob(detail::resident_weights(*constant_input(graph_, n, lower::kConvW), *shape))};
  const Binding b{.kind = BindingKind::Blob,
                  .index = add_blob(channel_floats(constant_input(graph_, n, lower::kConvB), yc.c))};
  emit(index, std::string(detail::resident_shader(packed, target_.f16_dot2_glsl)), std::move(constants),
       {x->binding, w, b, *slope, *residual, y->binding}, {},
       {shape->groups(), detail::div_up(yc.w, strip), static_cast<std::uint32_t>(rows)});
  // A group is one subgroup: always required, even where it is the driver's size.
  program_.dispatches.back().subgroup = shape->lanes;
  return {};
}

}  // namespace kirari::gpu::vk::net
