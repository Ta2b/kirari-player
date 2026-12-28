// The "enlarge" variants of a Conv; the contract is in conv_enlarge.h.
#include "gpu/vulkan/backend/net/conv_enlarge.h"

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

constexpr std::uint32_t kSide = 16;   // of a matrix
constexpr std::uint32_t kLanes = 32;  // of its subgroup
constexpr std::uint32_t kPhases = 4;  // output pixels of an input pixel, 2 × 2
constexpr std::uint32_t kKernel = 3;
constexpr std::uint32_t kMaxRows = 4;  // sixteen matrices of sums in a subgroup

// Is this tap of the 3 × 3 among the four that the phase reads: rows and columns 0 and 1 for an even output
// row or column, 1 and 2 for an odd one?
constexpr bool read_by(std::uint32_t phase, std::uint32_t tap) {
  const std::uint32_t down = (tap / kKernel) - (phase / 2), right = (tap % kKernel) - (phase % 2);
  return down < 2 && right < 2;  // below zero: beyond
}

bool phase_zeros(const lower::Tensor& w) {
  const std::size_t outputs = static_cast<std::size_t>(w.dims[0]) / kPhases;
  const std::size_t of_phase = outputs * static_cast<std::size_t>(w.dims[1]) * kKernel * kKernel;
  for (std::size_t i = 0; i < w.value.f.size(); ++i) {
    if (w.value.f[i] != 0.0F && !read_by(static_cast<std::uint32_t>(i / of_phase),
                                         static_cast<std::uint32_t>(i % (std::size_t{kKernel} * kKernel))))
      return false;
  }
  return true;
}

// The ConvTranspose had one bias per output channel: its phases share it.
bool same_bias(const lower::Tensor* bias) {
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

// The epilogue of the variant: the DepthToSpace alone.
bool only_enlarges(const lower::Epilogue& e) {
  return e.space == 2 && e.space_mode == lower::BlockMode::Dcr && e.act == lower::Activation::None &&
         !e.residual && !e.gate;
}

// The shape that the kernel computes, whatever the card and the weights.
bool one_window(const lower::Graph& graph, const lower::Node& node) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (attrs == nullptr || attrs->group != 1 || !only_enlarges(attrs->epilogue) || !float16_image(x) ||
      !float16_image(y) || x.dims[3] < kSide || constant_input(graph, node, lower::kConvW) == nullptr)
    return false;
  const auto win = conv_window(graph, node);
  return win &&
         std::array{win->kh, win->kw, win->sh, win->sw, win->dh, win->dw, win->pt, win->pl} ==
             std::array{kKernel, kKernel, 1U, 1U, 1U, 1U, 1U, 1U} &&
         y.dims[2] == 2 * x.dims[2] && y.dims[3] == 2 * x.dims[3];
}

}  // namespace

std::uint32_t enlarge_shared_bytes(std::uint32_t cin, std::uint32_t rows) {
  const std::uint32_t packs = cin / 8;
  const std::uint32_t pitch = packs + (((packs / 4) + 1) / 2);
  return (rows + 2) * (kSide + 2) * pitch * 16;
}

bool enlarge_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target,
                      std::uint32_t rows) {
  if (!target.matrix_enlarge || !target.f16_storage || !target.f16_math || !target.matrix_units ||
      matrix_subgroup(target) != kLanes || node.op != lower::OpKind::Conv || !one_window(graph, node))
    return false;
  const lower::Dims& x = graph.tensors[node.inputs[lower::kConvX]].dims;
  const lower::Dims& y = graph.tensors[node.outputs[0]].dims;
  return rows >= 1 && rows <= kMaxRows &&
         static_cast<std::uint32_t>(y[1]) / kSide * kLanes <= target.max_workgroup_invocations &&
         enlarge_shared_bytes(static_cast<std::uint32_t>(x[1]), rows) <= target.max_shared_memory &&
         div_up(static_cast<std::uint32_t>(x[2]), rows) <= kMaxGroups &&
         phase_zeros(*constant_input(graph, node, lower::kConvW)) &&
         same_bias(constant_input(graph, node, lower::kConvB));
}

void add_enlarge_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                            std::vector<KernelChoice>& out) {
  const std::uint32_t by_column = target.matrix_b_columns ? 1 : 0;
  std::vector<std::string_view> forms{kEnlarge};
  // The order of matrix_wino (net/conv_matrix_wino.cpp).
  if (target.matrix_f16_acc)
    forms.insert(target.matrix_b_columns ? forms.end() : forms.begin(), kEnlargeAcc16);
  for (const std::uint32_t rows : {4U, 2U}) {
    if (!enlarge_eligible(graph, node, target, rows)) continue;
    for (const std::string_view form : forms)
      out.push_back({.variant = std::string(form), .tuning = {rows, by_column}});
  }
}

std::vector<std::byte> enlarge_weights(const lower::Tensor& w, bool by_column) {
  const auto cout = static_cast<std::uint32_t>(w.dims[0]) / kPhases;
  const auto cin = static_cast<std::uint32_t>(w.dims[1]);
  const std::uint32_t out_tiles = cout / kSide;
  constexpr std::size_t kTileValues = std::size_t{kSide} * kSide;
  std::vector<std::byte> out(std::size_t{cin} * cout * kPhases * 4 * 2);
  for (std::uint32_t o = 0; o < cout * kPhases; ++o) {
    const std::uint32_t phase = o / cout, c = o % cout;
    for (std::uint32_t i = 0; i < cin; ++i) {
      const std::size_t place = by_column ? (std::size_t{c % kSide} * kSide) + (i % kSide)
                                          : (std::size_t{i % kSide} * kSide) + (c % kSide);
      for (std::uint32_t tap = 0; tap < 4; ++tap) {
        const std::size_t row = (phase / 2) + (tap / 2), column = (phase % 2) + (tap % 2);
        const std::uint16_t value = kernels::ref::float_to_half(
            w.value.f[(((((std::size_t{o} * cin) + i) * kKernel) + row) * kKernel) + column]);
        const std::size_t tile =
            (((((std::size_t{i / kSide} * kPhases) + phase) * 4) + tap) * out_tiles) + (c / kSide);
        std::memcpy(out.data() + (((tile * kTileValues) + place) * 2), &value, 2);
      }
    }
  }
  return out;
}

}  // namespace detail

std::expected<void, Refusal> Lowerer::conv_enlarge(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  const bool acc16 = choice.variant == detail::kEnlargeAcc16;
  if (choice.tuning.size() != 2 || choice.tuning[1] > 1)
    return detail::refuse_node(RefusalCode::InputMismatch, n, "incomplete enlarge tuning");
  const std::uint32_t rows = choice.tuning[0];
  if (!detail::enlarge_eligible(graph_, n, target_, rows) || (acc16 && !target_.matrix_f16_acc))
    return detail::refuse_node(RefusalCode::FeatureUnavailable, n, "enlarge unavailable for this node");
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  const std::uint32_t cout = y->desc.c;
  const Desc4 before = detail::result_desc(y->desc, std::get<lower::ConvAttrs>(n.attrs).epilogue);
  std::vector<std::uint32_t> constants =
      detail::conv_constants(x->desc, x->type, before, y->type, *win, 1, {});
  // Constants 30 to 32: the rows, the invocations of a group, the direction of the weights.
  for (const std::uint32_t c : {rows, cout / 16 * 32, choice.tuning[1]}) constants.push_back(c);
  const lower::Tensor& weights = *constant_input(graph_, n, lower::kConvW);
  const Binding w{.kind = BindingKind::Blob,
                  .index = add_blob(detail::enlarge_weights(weights, choice.tuning[1] == 1))};
  // The four phases share the bias of the ConvTranspose; 16 identical rows, a matrix per 16 channels.
  const std::vector<std::byte> row = channel_floats(constant_input(graph_, n, lower::kConvB), cout);
  std::vector<std::byte> bias;
  for (int i = 0; i < 16; ++i) std::ranges::copy(row, std::back_inserter(bias));
  const Binding b{.kind = BindingKind::Blob, .index = add_blob(std::move(bias))};
  emit(index, acc16 ? "net_conv_enlarge_acc16" : "net_conv_enlarge_f16", std::move(constants),
       {x->binding, w, b, Binding{}, Binding{}, y->binding}, {},
       {detail::div_up(x->desc.w, 16U), detail::div_up(x->desc.h, rows), x->desc.n});
  if (target_.subgroup_size != 32) program_.dispatches.back().subgroup = 32;
  return {};
}

}  // namespace kirari::gpu::vk::net
