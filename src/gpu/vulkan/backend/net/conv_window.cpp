// The "window" variants of a Conv; the contract is in conv_window.h.
#include "gpu/vulkan/backend/net/conv_window.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <iterator>
#include <string>
#include <utility>
#include <variant>

#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "kernels/ref/half.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

constexpr std::uint32_t kSide = 16;     // of a matrix
constexpr std::uint32_t kLanes = 32;    // of its subgroup
constexpr std::uint32_t kPhases = 4;    // output pixels of an input pixel, 2 × 2
constexpr std::uint32_t kMaxSums = 16;  // matrices of sums in a subgroup
constexpr std::uint32_t kMaxKernel = 5;
constexpr std::string_view kAcc16 = "_acc16";

// Is this tap of the 3 × 3 among the four that the phase reads: rows and columns 0 and 1 for an even output
// row or column, 1 and 2 for an odd one?
constexpr bool read_by(std::size_t phase, std::size_t tap) {
  const std::size_t down = (tap / 3) - (phase / 2), right = (tap % 3) - (phase % 2);
  return down < 2 && right < 2;  // below zero: beyond
}

// Zeros where the phases do not read, and one bias for the four, as a ConvTranspose leaves them.
bool phases_only(const lower::Tensor& w, const lower::Tensor* bias) {
  const std::vector<float>& values = w.value.f;
  const std::size_t of_phase = values.size() / kPhases;
  for (std::size_t i = 0; i < values.size(); ++i)
    if (values[i] != 0.0F && !read_by(i / of_phase, i % 9)) return false;
  if (bias == nullptr) return true;
  const std::vector<float>& b = bias->value.f;
  const std::size_t outputs = b.size() / kPhases;
  for (std::size_t i = outputs; i < b.size(); ++i)
    if (b[i] != b[i % outputs]) return false;
  return true;
}

bool float16_image(const lower::Tensor& t) {
  return t.known && t.dims.size() == 4 && t.type == lower::DataType::F16 &&
         t.layout == lower::Layout::Nhwc16 && t.dims[1] % kSide == 0;
}

bool enlarges_only(const lower::Epilogue& e) {
  return e.space == 2 && e.space_mode == lower::BlockMode::Dcr && e.act == lower::Activation::None &&
         !e.residual;
}

// The devices whose matrices it was written for.
bool matrices_fit(const Target& target) {
  return target.matrix_window && target.matrix_units && target.f16_storage && target.f16_math &&
         matrix_subgroup(target) == kLanes;
}

// A square stride of 1 or 2, and more than one tap.
bool taps_fit(const Window& win) {
  return win.dh == 1 && win.dw == 1 && win.sh == win.sw && win.sh <= 2 && win.kh * win.kw > 1 &&
         win.kh <= kMaxKernel && win.kw <= kMaxKernel;
}

// The epilogues that the kernel computes.
bool epilogue_fits(const lower::Graph& graph, const lower::Node& node, const lower::Epilogue& e) {
  if (e.gate || e.act == lower::Activation::PRelu) return false;
  if (e.space > 1) return enlarges_only(e);
  return !e.residual || float16_image(graph.tensors[node.inputs[lower::kConvResidual]]);
}

}  // namespace

std::uint32_t WindowShape::shared_bytes(std::uint32_t rows, std::uint32_t channels) const {
  const std::uint32_t packs = channels / 8;
  const std::uint32_t pitch = packs + (((packs / 4) + 1) / 2);
  const std::uint32_t window = (((rows - 1) * stride) + kh) * (((kSide - 1) * stride) + kw) * pitch * 16;
  return std::max(window, cout * kSide * 2);
}

std::uint32_t WindowShape::parts(std::uint32_t rows, std::uint32_t units) const {
  const std::uint32_t tiles = cout / kSide;
  const std::uint32_t groups = div_up(height, rows) * div_up(width, kSide);
  std::uint32_t parts = 1;
  while (parts < tiles && (tiles % parts != 0 || groups * parts < 2 * units)) ++parts;
  return parts;
}

std::optional<WindowShape> window_shape(const lower::Graph& graph, const lower::Node& node,
                                        const Target& target) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (!matrices_fit(target) || node.op != lower::OpKind::Conv || attrs == nullptr || attrs->group != 1)
    return std::nullopt;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  const lower::Tensor* w = constant_input(graph, node, lower::kConvW);
  if (w == nullptr || !float16_image(x) || !float16_image(y) || !epilogue_fits(graph, node, attrs->epilogue))
    return std::nullopt;
  const auto win = conv_window(graph, node);
  if (!win || !taps_fit(*win)) return std::nullopt;
  const bool enlarges = attrs->epilogue.space == 2;
  if (enlarges &&
      (std::array{win->kh, win->kw, win->sh, win->pt, win->pl} != std::array{3U, 3U, 1U, 1U, 1U} ||
       !phases_only(*w, constant_input(graph, node, lower::kConvB))))
    return std::nullopt;
  const std::int64_t up = enlarges ? 2 : 1;
  const auto cout = static_cast<std::uint32_t>(y.dims[1]);
  if (y.dims[3] / up < kSide || cout / kSide * kLanes > target.max_workgroup_invocations) return std::nullopt;
  return WindowShape{.cin = static_cast<std::uint32_t>(x.dims[1]),
                     .cout = cout,
                     .height = static_cast<std::uint32_t>(y.dims[2] / up),
                     .width = static_cast<std::uint32_t>(y.dims[3] / up),
                     .kh = win->kh,
                     .kw = win->kw,
                     .stride = win->sh,
                     .enlarges = enlarges};
}

namespace {

bool window_fits(const WindowShape& shape, const Target& target, std::uint32_t rows, std::uint32_t channels) {
  return rows != 0 && rows * (shape.enlarges ? kPhases : 1) <= kMaxSums && channels != 0 &&
         channels % kSide == 0 && shape.cin % channels == 0 &&
         shape.shared_bytes(rows, channels) <= target.max_shared_memory &&
         div_up(shape.height, rows) <= kMaxGroups;
}

}  // namespace

void add_window_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                           std::vector<KernelChoice>& out) {
  const auto shape = window_shape(graph, node, target);
  if (!shape) return;
  const std::uint32_t held = target.matrix_columns_held ? 1 : 0;
  const std::string floats(shape->enlarges ? kEnlarge : kWindow);
  std::vector<std::string> forms{floats};
  // The order of matrix_wino (net/conv_matrix_wino.cpp).
  if (target.matrix_f16_acc)
    forms.insert(target.matrix_float_pace ? forms.end() : forms.begin(), floats + std::string(kAcc16));
  // Four rows first: ahead of eight on the five shapes of [.window_bench], on an R9700.
  for (const std::uint32_t rows : shape->enlarges ? std::array{4U, 2U} : std::array{4U, 8U}) {
    for (const std::uint32_t channels : {32U, 64U, 16U, 128U}) {
      if (!window_fits(*shape, target, rows, channels)) continue;
      for (const std::string& form : forms)
        out.push_back(
            {.variant = form, .tuning = {rows, channels, held, shape->parts(rows, target.compute_units)}});
    }
  }
}

std::vector<std::byte> window_weights(const lower::Tensor& w, bool enlarges) {
  const std::uint32_t phases = enlarges ? kPhases : 1;
  const auto cout = static_cast<std::uint32_t>(w.dims[0]) / phases;
  const auto cin = static_cast<std::uint32_t>(w.dims[1]);
  const auto kh = static_cast<std::uint32_t>(w.dims[2]), kw = static_cast<std::uint32_t>(w.dims[3]);
  const std::uint32_t across = enlarges ? 2 : kw, taps = (enlarges ? 2 : kh) * across;
  const std::uint32_t out_tiles = cout / kSide;
  constexpr std::size_t kTileValues = std::size_t{kSide} * kSide;
  std::vector<std::byte> out(std::size_t{cin} * cout * phases * taps * 2);
  for (std::uint32_t o = 0; o < cout * phases; ++o) {
    const std::uint32_t phase = o / cout, c = o % cout;
    for (std::uint32_t i = 0; i < cin; ++i) {
      const std::size_t place = (std::size_t{c % kSide} * kSide) + (i % kSide);
      for (std::uint32_t tap = 0; tap < taps; ++tap) {
        const std::size_t row = (phase / 2) + (tap / across), column = (phase % 2) + (tap % across);
        const std::uint16_t value = kernels::ref::float_to_half(
            w.value.f[(((((std::size_t{o} * cin) + i) * kh) + row) * kw) + column]);
        const std::size_t tile =
            (((((std::size_t{i / kSide} * phases) + phase) * taps) + tap) * out_tiles) + (c / kSide);
        std::memcpy(out.data() + (((tile * kTileValues) + place) * 2), &value, 2);
      }
    }
  }
  return out;
}

}  // namespace detail

std::expected<void, Refusal> Lowerer::conv_window_matrix(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  const bool acc16 = choice.variant.ends_with(detail::kAcc16);
  if (choice.tuning.size() != 4 || choice.tuning[2] > 1)
    return detail::refuse_node(RefusalCode::InputMismatch, n, "incomplete window tuning");
  const std::uint32_t rows = choice.tuning[0], channels = choice.tuning[1], held = choice.tuning[2],
                      parts = choice.tuning[3];
  const auto shape = detail::window_shape(graph_, n, target_);
  if (!shape || (acc16 && !target_.matrix_f16_acc))
    return detail::refuse_node(RefusalCode::FeatureUnavailable, n, "window unavailable for this node");
  if (!detail::window_fits(*shape, target_, rows, channels) || parts == 0 ||
      shape->cout / detail::kSide % parts != 0)
    return detail::refuse_node(RefusalCode::InputMismatch, n, "window tuning out of bounds");
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  const lower::Epilogue& epilogue = std::get<lower::ConvAttrs>(n.attrs).epilogue;
  detail::ConvConstants e;
  const auto residual = conv_residual(n, epilogue, e);
  if (!residual) return std::unexpected(residual.error());
  const Desc4 computed = detail::result_desc(y->desc, epilogue);
  std::vector<std::uint32_t> constants =
      detail::conv_constants(x->desc, x->type, computed, y->type, *win, 1, e);
  // Constants 30 to 35: the rows, the invocations of a group, Target::matrix_columns_held, the channels of a
  // window, the DepthToSpace, the groups that share the output channels.
  for (const std::uint32_t c : {rows, shape->cout / detail::kSide / parts * detail::kLanes, held, channels,
                                shape->enlarges ? 2U : 0U, parts})
    constants.push_back(c);
  const Binding w{
      .kind = BindingKind::Blob,
      .index = add_blob(detail::window_weights(*constant_input(graph_, n, lower::kConvW), shape->enlarges))};
  // 16 identical rows, a matrix per 16 channels; the phases share the bias of their ConvTranspose.
  const std::vector<std::byte> row = channel_floats(constant_input(graph_, n, lower::kConvB), shape->cout);
  std::vector<std::byte> bias;
  for (std::uint32_t i = 0; i < detail::kSide; ++i) std::ranges::copy(row, std::back_inserter(bias));
  const Binding b{.kind = BindingKind::Blob, .index = add_blob(std::move(bias))};
  emit(index, acc16 ? "net_conv_window_acc16" : "net_conv_window_f16", std::move(constants),
       {x->binding, w, b, Binding{}, *residual, y->binding}, {},
       {detail::div_up(computed.w, detail::kSide), detail::div_up(computed.h, rows), computed.n * parts});
  if (target_.subgroup_size != detail::kLanes) program_.dispatches.back().subgroup = detail::kLanes;
  return {};
}

}  // namespace kirari::gpu::vk::net
