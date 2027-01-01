// The matrix_product variant of a MatMul; the contract is in mat_mul_matrix.h.
#include "gpu/vulkan/backend/net/mat_mul_matrix.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

// Of the kernel: a tile of the product, its subgroups of 32, and its shared memory.
constexpr std::uint32_t kTileSide = 64;
constexpr std::uint32_t kSubgroup = 32;
constexpr std::uint32_t kInvocations = 4 * kSubgroup;
constexpr std::uint32_t kSharedBytes = 2 * ((64 * 5) + (32 * 9)) * 16;

}  // namespace

bool matrix_product_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target) {
  constexpr std::int64_t kLeast = 16;
  if (node.op != lower::OpKind::MatMul || !target.matrix_units || !target.f16_storage || !target.f16_math ||
      kInvocations > target.max_workgroup_invocations || kSharedBytes > target.max_shared_memory)
    return false;
  const auto suits = [&](lower::TensorId id) {
    const lower::Tensor& t = graph.tensors[id];
    return t.known && t.dims.size() >= 2 && t.dims.size() <= 4 && t.type == lower::DataType::F16 &&
           t.layout == lower::Layout::Nchw && t.dims.back() >= kLeast &&
           t.dims[t.dims.size() - 2] >= kLeast && t.dims.back() % 4 == 0;
  };
  return suits(node.inputs[0]) && suits(node.inputs[1]) && suits(node.outputs[0]);
}

std::vector<KernelChoice> mat_mul_candidates(const lower::Graph& graph, const lower::Node& node,
                                             const Target& target) {
  std::vector<KernelChoice> out{{.variant = "direct"}};
  if (matrix_product_eligible(graph, node, target)) out.push_back({.variant = std::string(kMatrixProduct)});
  return out;
}

}  // namespace detail

std::expected<void, Refusal> Lowerer::mat_mul_matrix(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  if (!detail::matrix_product_eligible(graph_, n, target_))
    return detail::refuse_node(RefusalCode::FeatureUnavailable, n, "matrix_product does not suit this layer");
  const auto factors = product(index);
  if (!factors) return std::unexpected(factors.error());
  const auto& [a, b, y] = *factors;
  const std::array<std::uint32_t, 3> groups{detail::div_up(y.desc.w, detail::kTileSide),
                                            detail::div_up(y.desc.h, detail::kTileSide), y.desc.n * y.desc.c};
  if (std::ranges::max(groups) > detail::kMaxGroups)
    return detail::refuse_node(RefusalCode::ShapeInvalid, n, "matrix_product: too many groups");
  std::vector<std::uint32_t> push;
  for (const Bound& t : *factors) detail::put(push, t.desc);
  // Full-rate float16_t accumulation stays within tolerance up to 128 inner terms; larger reductions keep FP32.
  const bool acc16 = target_.matrix_f16_acc && a.desc.w <= 128u;
  emit(index, acc16 ? "net_mat_mul_matrix_acc16" : "net_mat_mul_matrix_f16",
       {y.desc.h, a.desc.w, y.desc.w}, {a.binding, b.binding, y.binding}, push, groups);
  if (target_.subgroup_size != detail::kSubgroup) program_.dispatches.back().subgroup = detail::kSubgroup;
  return {};
}

}  // namespace kirari::gpu::vk::net
