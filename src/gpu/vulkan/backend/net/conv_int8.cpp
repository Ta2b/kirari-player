// The coopmat_int8 variant of an INT8 Conv; the contract is in conv_int8.h.
#include "gpu/vulkan/backend/net/conv_int8.h"

#include <string>
#include <utility>
#include <variant>

#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "kirari_vk_backend_spirv.h"
#include "lower/int8_weights.h"

namespace kirari::gpu::vk::net::detail {
namespace {

const lower::Tensor* constant_weights(const lower::Graph& graph, const lower::Node& node) {
  if (!has_input(node, lower::kConvW)) return nullptr;
  const lower::Tensor& t = graph.tensors[node.inputs[lower::kConvW]];
  return t.kind == lower::TensorKind::Constant ? &t : nullptr;
}

}  // namespace

std::uint32_t matrix_subgroup(const Target& target) {
  if (target.subgroup_min != 0 && target.subgroup_min <= 32 && target.subgroup_max >= 32) return 32;
  return target.subgroup_size;
}

bool int8_matrix_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (node.op != lower::OpKind::Conv || attrs == nullptr || !target.matrix_i8 || !(attrs->in_quant > 0.0F) ||
      attrs->group != 1 || target.subgroup_size == 0)
    return false;
  if (spirv::words(kMatrixInt8Shader).empty()) return false;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  const lower::Tensor* w = constant_weights(graph, node);
  if (!x.known || !y.known || y.dims.size() != 4 || w == nullptr) return false;
  const lower::Dims result = lower::conv_result_dims(y.dims, attrs->epilogue);
  return x.type == lower::DataType::F16 && x.layout == lower::Layout::Nhwc16 && (result[1] + 15) / 16 <= 16 &&
         lower::recover_int8_weights(w->value).has_value();
}

void add_int8_matrix_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                                std::vector<KernelChoice>& out) {
  if (!int8_matrix_eligible(graph, node, target)) return;
  const std::string variant(kMatrixInt8);
  const auto& attrs = std::get<lower::ConvAttrs>(node.attrs);
  const lower::Dims result = lower::conv_result_dims(graph.tensors[node.outputs[0]].dims, attrs.epilogue);
  const auto tiles = static_cast<std::uint32_t>((result[1] + 15) / 16);
  const std::uint64_t pixels = static_cast<std::uint64_t>(result[2]) * static_cast<std::uint64_t>(result[3]);
  for (const std::uint32_t subgroups : {4U, 2U, 8U}) {
    for (const std::uint32_t tm : {2U, 1U, 4U}) {
      const std::uint64_t block = static_cast<std::uint64_t>(subgroups) * tm * 16;
      if ((pixels + block - 1) / block > target.max_workgroup_count_x) continue;
      if (tm * tiles > 16 || subgroups * matrix_subgroup(target) > target.max_workgroup_invocations ||
          matrix_shared_bytes(subgroups, tm, 16, 0) > target.max_shared_memory) {
        continue;
      }
      out.push_back({.variant = variant, .tuning = {tm, subgroups}});
      if (tm == 2 && matrix_shared_bytes(subgroups, tm, 16, tiles * 16) <= target.max_shared_memory)
        out.push_back({.variant = variant, .tuning = {tm, subgroups, 1}});
    }
  }
}

std::optional<Int8Blobs> int8_blobs(const lower::Tensor& weights, const lower::Tensor* bias, float in_scale,
                                    std::uint32_t cin_padded, std::uint32_t cout_padded) {
  auto recovered = lower::recover_int8_weights(weights.value);
  if (!recovered) return std::nullopt;
  return Int8Blobs{.weights = matrix_weights_bytes(weights.dims, recovered->bytes, cin_padded, cout_padded),
                   .bias = int8_bias_and_scales(bias, recovered->scale, in_scale, cout_padded)};
}

}  // namespace kirari::gpu::vk::net::detail
