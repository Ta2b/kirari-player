// The matrix_resident variant of a float16 Conv; the contract is in conv_resident_matrix.h.
#include "gpu/vulkan/backend/net/conv_resident_matrix.h"

#include <algorithm>
#include <iterator>
#include <string>
#include <utility>
#include <variant>

#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/conv_resident_wino.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/matrix_form.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

constexpr std::uint32_t kLanes = 32;  // of a subgroup
constexpr std::uint32_t kSide = 16;   // of a matrix

bool suits(const Window& win) {
  const auto side = [](std::uint32_t k) { return k >= 1 && k <= 5; };
  const auto stride = [](std::uint32_t s) { return s == 1 || s == 2; };
  return side(win.kh) && side(win.kw) && stride(win.sh) && stride(win.sw) && win.dh == 1 && win.dw == 1;
}

// Tiles of weights of a subgroup: a card that keeps a half per register (Target::matrix_f16_sums_wide) holds
// two times fewer.
std::uint32_t most_held(const Target& target) {
  return target.matrix_f16_sums_wide ? 18 : 36;
}

constexpr std::uint32_t kGroup = 8;  // subgroups of a group, at most: as many as a unit runs well at once

// The subgroups that share the input channels, so that the weights of each one hold: a power of two if one
// does, which fills the unit; 0: none.
std::uint32_t parts_of(const ResidentMatrixShape& s, std::uint32_t most) {
  for (const std::uint32_t parts : {1U, 2U, 4U, 8U, 3U, 5U, 6U, 7U})
    if (s.in_tiles() % parts == 0 && s.kh * s.kw * (s.in_tiles() / parts) <= most) return parts;
  return 0;
}

// Where a row of outputs costs more to read than to multiply, a group makes several tiles of channels of it.
std::uint32_t shares_of(const ResidentMatrixShape& s) {
  std::uint32_t best = 1;
  if (s.kh * s.kw != 1 && s.sh != 2) return best;
  for (const std::uint32_t shares : {2U, 3U, 4U}) {
    const bool halves = shares != 3 || s.out_tiles() % 2 != 0;
    if (halves && s.out_tiles() % shares == 0 && s.parts * shares <= kGroup) best = shares;
  }
  return best;
}

// The subgroups that a unit runs at once: more of them where they wait for the memory.
std::uint32_t at_once(const ResidentMatrixShape& s) {
  if (s.kh * s.kw == 1) return s.shares == 3 ? 12 : kGroup;
  if (s.sh != 2) return kGroup;
  if (s.held() > 27) return 4;
  if (s.held() > 18) return 8;
  return s.held() > 9 ? 12 : 16;
}

}  // namespace

std::uint32_t ResidentMatrixShape::registers() const {
  constexpr std::uint32_t kHalves = kSide * kSide / 2 / kLanes;  // of a float16 matrix, by pairs
  constexpr std::uint32_t kFloats = kSide * kSide / kLanes;
  const std::uint32_t sums = (live() + (parts > 1 ? 1 : 0)) * outs * tm;
  return (held() * kHalves) + ((sums + outs) * kFloats);
}

std::uint32_t ResidentMatrixShape::shared_bytes() const {
  constexpr std::uint32_t kPack = 16;  // bytes of a uvec4
  const std::uint32_t window = ((width() - 1) * sw) + kw;
  const std::uint32_t rows = 2 * sh * window * ((2 * in_tiles()) + 1);
  const std::uint32_t given = 2 * (parts - 1) * columns * shares * outs * tm * 64;
  return (rows + given + (subgroups() * 64)) * kPack;
}

ResidentMatrixShape resident_matrix_cut(ResidentMatrixShape s, const ResidentMatrixWork& work,
                                        const Target& target) {
  s.tm = s.outs = s.shares = s.columns = 1;
  s.groups = 0;  // none
  s.parts = parts_of(s, most_held(target));
  if (s.parts == 0) return s;
  s.shares = shares_of(s);
  if (s.kh * s.kw == 1) {
    s.tm = 4;
  } else if (s.sh == 1 && s.held() <= 9) {
    s.tm = 2;
  }
  while (s.tm > 1 && s.shared_bytes() > target.max_shared_memory) s.tm /= 2;
  while (s.shares > 1 && s.shared_bytes() > target.max_shared_memory)
    s.shares = s.shares == 3 ? 1 : s.shares / 2;
  if (s.shared_bytes() > target.max_shared_memory ||
      s.subgroups() * kLanes > target.max_workgroup_invocations)
    return s;
  s.groups = std::max(1U, at_once(s) * work.units / (s.subgroups() * s.splits()));
  return s;
}

std::optional<KernelChoice> resident_matrix_choice(const lower::Graph& graph, const lower::Node& node,
                                                   const Target& target) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (node.op != lower::OpKind::Conv || attrs == nullptr || attrs->group != 1 ||
      constant_input(graph, node, lower::kConvW) == nullptr)
    return std::nullopt;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (!x.known || !y.known || x.dims.size() != 4 || y.dims.size() != 4 || x.type != lower::DataType::F16 ||
      x.layout != lower::Layout::Nhwc16)
    return std::nullopt;
  const auto win = conv_window(graph, node);
  if (!win || !suits(*win)) return std::nullopt;
  const lower::Dims result = lower::conv_result_dims(y.dims, attrs->epilogue);
  const ResidentMatrixShape shape{.cin = static_cast<std::uint32_t>(x.dims[1]),
                                  .cout = static_cast<std::uint32_t>(result[1]),
                                  .kh = win->kh,
                                  .kw = win->kw,
                                  .sh = win->sh,
                                  .sw = win->sw};
  constexpr std::uint32_t kUnits = 32;  // of a card that does not say
  const std::uint32_t units = target.compute_units == 0 ? kUnits : target.compute_units;
  const ResidentMatrixWork work{.images = static_cast<std::uint32_t>(result[0]),
                                .height = static_cast<std::uint32_t>(result[2]),
                                .width = static_cast<std::uint32_t>(result[3]),
                                .units = units};
  const ResidentMatrixShape s = resident_matrix_cut(shape, work, target);
  if (s.groups == 0) return std::nullopt;
  return KernelChoice{
      .variant = std::string(kMatrixResident),
      .tuning = {s.tm, s.outs, s.parts, s.shares, s.columns, s.groups, target.weights_columns ? 1U : 0U}};
}

void add_matrix_resident_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                                    std::vector<KernelChoice>& out) {
  if (!target.matrix_resident) return;
  const auto offer = [&](std::optional<KernelChoice> choice, std::string_view acc16) {
    if (!choice) return;
    if (target.matrix_f16_acc) out.push_back({.variant = std::string(acc16), .tuning = choice->tuning});
    out.push_back(std::move(*choice));
  };
  offer(resident_wino_choice(graph, node, target), kResidentWinoAcc16);
  offer(resident_matrix_choice(graph, node, target), kMatrixResidentAcc16);
}

namespace {

// The residual is x: read in shared memory, where its rows are already, as they came.
bool residual_is_input(const lower::Node& n, const ConvConstants& e, const Window& win, const Desc4& x,
                       const Desc4& y) {
  return e.residual == 1 && n.inputs[lower::kConvResidual] == n.inputs[lower::kConvX] &&
         std::get<lower::ConvAttrs>(n.attrs).in_slope == 1.0F && win.sh == 1 && win.sw == 1 && x.c == y.c &&
         x.h == y.h && x.w == y.w;
}

// 16 identical rows of biases.
std::vector<std::byte> bias_rows(const lower::Tensor* bias, std::uint32_t cout) {
  const std::vector<std::byte> row = channel_floats(bias, cout);
  std::vector<std::byte> out;
  out.reserve(row.size() * kSide);
  for (std::uint32_t r = 0; r < kSide; ++r) std::ranges::copy(row, std::back_inserter(out));
  return out;
}

}  // namespace
}  // namespace detail

std::expected<void, Refusal> Lowerer::conv_resident_matrix(std::size_t index, const KernelChoice& choice) {
  using detail::div_up;
  using detail::kLanes;
  using detail::kSide;
  const lower::Node& n = graph_.nodes[index];
  if (choice.tuning.size() != 7)
    return detail::refuse_node(RefusalCode::InputMismatch, n, "incomplete matrix_resident tuning");
  const auto& attrs = std::get<lower::ConvAttrs>(n.attrs);
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const Desc4 yc = detail::result_desc(y->desc, attrs.epilogue);
  const auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  const detail::ResidentMatrixShape s{.cin = x->desc.c,
                                      .cout = yc.c,
                                      .kh = win->kh,
                                      .kw = win->kw,
                                      .sh = win->sh,
                                      .sw = win->sw,
                                      .tm = choice.tuning[0],
                                      .outs = choice.tuning[1],
                                      .parts = choice.tuning[2],
                                      .shares = choice.tuning[3],
                                      .columns = choice.tuning[4],
                                      .groups = choice.tuning[5]};
  detail::ConvConstants e;
  const auto residual = conv_residual(n, attrs.epilogue, e);
  if (!residual) return std::unexpected(residual.error());
  const auto slope = prelu_slope(n, attrs.epilogue, yc.c);
  if (!slope) return std::unexpected(slope.error());
  const bool same = detail::residual_is_input(n, e, *win, x->desc, yc);
  const std::uint32_t cin = s.in_tiles() * kSide;
  const std::uint32_t cout = s.out_tiles() * kSide;
  std::vector<std::uint32_t> constants = detail::conv_constants(x->desc, x->type, yc, y->type, *win, 1, e);
  constants.push_back(s.tm);
  constants.push_back(s.subgroups() * kLanes);
  constants.push_back(s.outs);
  std::ranges::copy(detail::space_constants(attrs.epilogue), std::back_inserter(constants));
  // Every tile of outputs written whole (WHOLE of the shader, on strips that fill the image): no shared
  // memory for the others.
  const bool plain_residual = e.residual == 0 || (e.residual == 1 && (same || (e.tr == 1 && e.lr == 1)));
  const bool filled = y->type == 1 && yc.order == 1 && constants[33] <= 1 &&
                      attrs.epilogue.act != lower::Activation::PRelu && plain_residual &&
                      yc.w % s.width() == 0;
  constants.insert(constants.end(), {choice.tuning[6], s.parts, s.shares, same ? 1U : 0U, filled ? 0U : 64U});
  const lower::Tensor& weights = *constant_input(graph_, n, lower::kConvW);
  const Binding w{.kind = BindingKind::Blob,
                  .index = add_blob(choice.tuning[6] == 1 ? matrix_weights_columns(weights, cin, cout)
                                                          : matrix_weights_tiled(weights, cin, cout))};
  const Binding b{.kind = BindingKind::Blob,
                  .index = add_blob(detail::bias_rows(constant_input(graph_, n, lower::kConvB), cout))};
  const MatrixForm form = target_.matrix_units ? matrix_form(target_) : MatrixForm::Emulated;
  emit(index,
       matrix_shader(choice.variant == detail::kMatrixResidentAcc16 ? "net_conv_resident_matrix_acc16"
                                                                    : "net_conv_resident_matrix_f16",
                     form),
       std::move(constants), {x->binding, w, b, *slope, *residual, y->binding}, {},
       {s.groups, s.splits(), 1});
  if (target_.subgroup_size != kLanes) program_.dispatches.back().subgroup = matrix_form_subgroup(form);
  return {};
}

}  // namespace kirari::gpu::vk::net
