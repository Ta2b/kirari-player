// The coopmat_m8 variant (8 × 16 × 16 tiles); the contract is in conv_m8.h.
#include "gpu/vulkan/backend/net/conv_m8.h"

#include <array>
#include <string>
#include <variant>

#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

constexpr std::uint32_t kSubgroup = 16;

// Does the setting fit in the device? At most 16 sum tiles per subgroup (tm × tiles), the dispatch groups
// within the limit in x, the invocations of the group, the shared memory at the smallest channel pack (16)
// with B shared over np channels, or without shared B (np = 0).
bool tuning_fits(const Target& target, std::uint64_t pixels, std::uint32_t tiles, std::uint32_t subgroups,
                 std::uint32_t tm, std::uint32_t np) {
  if (tm < 1 || tm > 16 || subgroups < 1 || subgroups > 64 || tm * tiles > 16) return false;
  const std::uint64_t block = static_cast<std::uint64_t>(subgroups) * tm * kMatrixM8Pixels;
  return (pixels + block - 1) / block <= target.max_workgroup_count_x &&
         subgroups * kSubgroup <= target.max_workgroup_invocations &&
         matrix_m8_shared_bytes(subgroups, tm, 16, np) <= target.max_shared_memory;
}

// Input channels per step: the largest of 64, 32, 16 that divides cinp and fits in shared memory (like
// matrix_step_channels, net/lower_conv.cpp).
std::uint32_t step_channels(std::uint32_t cinp, std::uint32_t subgroups, std::uint32_t tm, std::uint32_t np,
                            std::uint32_t max_shared) {
  for (const std::uint32_t kc : {64U, 32U}) {
    if (cinp % kc == 0 && matrix_m8_shared_bytes(subgroups, tm, kc, np) <= max_shared) return kc;
  }
  return 16;
}

}  // namespace

std::uint32_t matrix_m8_subgroup(const Target& target) {
  return target.subgroup_min != 0 && target.subgroup_min <= kSubgroup && target.subgroup_max >= kSubgroup
             ? kSubgroup
             : 0;
}

std::uint32_t matrix_m8_shared_bytes(std::uint32_t subgroups, std::uint32_t tm, std::uint32_t kc,
                                     std::uint32_t np) {
  const std::uint32_t row = (kc / 8) + ((kc / 32) + 1) / 2;  // AS: uvec4 of a row of A
  const std::uint32_t b_quads = np == 0 ? 1 : kc * np / 8;   // BBUF: one uvec4 without shared B
  return (2 * subgroups * tm * kMatrixM8Pixels * row * 16) + (subgroups * kMatrixM8Pixels * 16 * 4) +
         (2 * b_quads * 16);
}

bool matrix_m8_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (node.op != lower::OpKind::Conv || attrs == nullptr || !target.matrix_m8 ||
      matrix_m8_subgroup(target) == 0 || attrs->group != 1 || attrs->in_quant > 0.0F ||
      attrs->out_quant > 0.0F || constant_input(graph, node, lower::kConvW) == nullptr)
    return false;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (!x.known || !y.known || y.dims.size() != 4) return false;
  const lower::Dims result = lower::conv_result_dims(y.dims, attrs->epilogue);
  return x.type == lower::DataType::F16 && x.layout == lower::Layout::Nhwc16 && (result[1] + 15) / 16 <= 16;
}

void add_matrix_m8_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                              std::vector<KernelChoice>& out) {
  if (!matrix_m8_eligible(graph, node, target)) return;
  const auto& attrs = std::get<lower::ConvAttrs>(node.attrs);
  const lower::Dims result = lower::conv_result_dims(graph.tensors[node.outputs[0]].dims, attrs.epilogue);
  const auto tiles = static_cast<std::uint32_t>((result[1] + 15) / 16);
  const std::uint64_t pixels = static_cast<std::uint64_t>(result[2]) * static_cast<std::uint64_t>(result[3]);
  for (const std::uint32_t subgroups : {4U, 2U, 8U}) {
    for (const std::uint32_t tm : {2U, 1U, 4U}) {
      if (!tuning_fits(target, pixels, tiles, subgroups, tm, 0)) continue;
      out.push_back({.variant = std::string(kMatrixM8), .tuning = {tm, subgroups}});
      if (tm == 2 && tuning_fits(target, pixels, tiles, subgroups, tm, tiles * 16))
        out.push_back({.variant = std::string(kMatrixM8), .tuning = {tm, subgroups, 1}});
    }
  }
}

}  // namespace detail

std::expected<void, Refusal> Lowerer::conv_matrix_m8(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  if (choice.variant != detail::kMatrixM8 || choice.tuning.size() < 2 || choice.tuning.size() > 3)
    return detail::refuse_node(RefusalCode::InputMismatch, n, "incomplete coopmat_m8 tuning");
  if (!detail::matrix_m8_eligible(graph_, n, target_)) {
    return detail::refuse_node(RefusalCode::FeatureUnavailable, n,
                               "8 × 16 × 16 tiles unavailable for this node");
  }
  const std::uint32_t tm = choice.tuning[0];
  const std::uint32_t subgroups = choice.tuning[1];
  const std::uint32_t shared_b = choice.tuning.size() == 3 ? choice.tuning[2] : 0;  // B in shared memory
  const auto& attrs = std::get<lower::ConvAttrs>(n.attrs);
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const Desc4 yc =
      detail::result_desc(y->desc, attrs.epilogue);  // computed shape, before the fused DepthToSpace
  const std::uint32_t tiles = (yc.c + 15) / 16;
  const std::uint32_t np_shared = shared_b == 1 ? tiles * 16 : 0;
  const std::uint64_t pixels = static_cast<std::uint64_t>(yc.h) * yc.w;
  if (shared_b > 1 || !detail::tuning_fits(target_, pixels, tiles, subgroups, tm, np_shared) ||
      x->desc.n > detail::kMaxGroups)
    return detail::refuse_node(RefusalCode::InputMismatch, n, "coopmat_m8 tuning out of bounds");
  auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());

  detail::ConvConstants e;
  const auto residual = conv_residual(n, attrs.epilogue, e);
  if (!residual) return std::unexpected(residual.error());
  const auto slope = prelu_slope(n, attrs.epilogue, yc.c);
  if (!slope) return std::unexpected(slope.error());
  // Constants 30 to 39 of net_conv_coopmat.glsl: TM, WG, SGS, KC, SPACE, SPACE_CRD, SHARED_B, then
  // DIRECT_EPI, HALO and NTG at 0 (absent from the _m8 kernel).
  const std::uint32_t sgs = detail::matrix_m8_subgroup(target_);
  std::vector<std::uint32_t> constants = detail::conv_constants(x->desc, x->type, yc, y->type, *win, 1, e);
  constants.push_back(tm);
  constants.push_back(subgroups * sgs);
  constants.push_back(sgs);
  constants.push_back(
      detail::step_channels(ckp(x->desc), subgroups, tm, np_shared, target_.max_shared_memory));
  for (const std::uint32_t c : detail::space_constants(attrs.epilogue)) constants.push_back(c);
  constants.push_back(shared_b);
  constants.push_back(0);
  constants.push_back(0);
  constants.push_back(0);
  const Binding w{
      .kind = BindingKind::Blob,
      .index = add_blob(matrix_weights(graph_.tensors[n.inputs[lower::kConvW]], ckp(x->desc), tiles * 16))};
  const Binding b{.kind = BindingKind::Blob,
                  .index = add_blob(channel_floats(constant_input(graph_, n, lower::kConvB), yc.c))};
  const std::uint64_t bm = static_cast<std::uint64_t>(subgroups) * tm * detail::kMatrixM8Pixels;
  emit(index, std::string(detail::kMatrixM8Shader), std::move(constants),
       {x->binding, w, b, *slope, *residual, y->binding}, {},
       {static_cast<std::uint32_t>((pixels + bm - 1) / bm), 1, x->desc.n});
  // Always required, even if it equals subgroupSize: without it, an Intel driver picks SIMD8, 16 or 32 shader
  // by shader, and the tile would be spread over a different number of invocations than the one SGS assumes.
  program_.dispatches.back().subgroup = sgs;
  return {};
}

}  // namespace kirari::gpu::vk::net
