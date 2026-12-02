#include "gpu/vulkan/backend/net/conv_low_bit.h"

#include <string>
#include <utility>
#include <variant>

#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "kirari_vk_backend_spirv.h"
#include "lower/fp8_weights.h"

namespace kirari::gpu::vk::net::detail {
namespace {

constexpr std::string_view kFp8Shader = "net_conv_coopmat_fp8_f16";
constexpr std::string_view kInt8Shader = "net_conv_coopmat_int8_f16";

const lower::Tensor* constant_weights(const lower::Graph& graph, const lower::Node& node) {
  if (!has_input(node, lower::kConvW)) return nullptr;
  const lower::Tensor& t = graph.tensors[node.inputs[lower::kConvW]];
  return t.kind == lower::TensorKind::Constant ? &t : nullptr;
}

bool weights_on_grid(const lower::Value& weights, lower::QuantGrid grid) {
  return grid == lower::QuantGrid::Int8 ? lower::recover_int8_weights(weights).has_value()
                                        : lower::recover_fp8_weights(weights).has_value();
}

bool tiles_offered(const Target& target, lower::QuantGrid grid) {
  return grid == lower::QuantGrid::Int8 ? target.matrix_i8 : target.matrix_f8;
}

}  // namespace

std::optional<lower::QuantGrid> low_bit_grid(std::string_view variant) {
  if (variant == kMatrixFp8) return lower::QuantGrid::E4m3;
  if (variant == kMatrixInt8) return lower::QuantGrid::Int8;
  return std::nullopt;
}

std::string_view low_bit_shader(lower::QuantGrid grid) {
  return grid == lower::QuantGrid::Int8 ? kInt8Shader : kFp8Shader;
}

float grid_scale(const lower::ConvAttrs& attrs, float scale) {
  return attrs.quant_grid == lower::QuantGrid::Int8 && scale > 0.0F ? -scale : scale;
}

std::uint32_t matrix_subgroup(const Target& target) {
  if (target.subgroup_min != 0 && target.subgroup_min <= 32 && target.subgroup_max >= 32) return 32;
  return target.subgroup_size;
}

bool low_bit_eligible(const lower::Graph& graph, const lower::Node& node, const Target& target,
                      lower::QuantGrid grid) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (node.op != lower::OpKind::Conv || attrs == nullptr || !tiles_offered(target, grid) ||
      attrs->quant_grid != grid || !(attrs->in_quant > 0.0F) || attrs->group != 1 ||
      target.subgroup_size == 0)
    return false;
  if (spirv::words(low_bit_shader(grid)).empty()) return false;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  const lower::Tensor* w = constant_weights(graph, node);
  if (!x.known || !y.known || y.dims.size() != 4 || w == nullptr) return false;
  const lower::Dims result = lower::conv_result_dims(y.dims, attrs->epilogue);
  return x.type == lower::DataType::F16 && x.layout == lower::Layout::Nhwc16 && (result[1] + 15) / 16 <= 16 &&
         weights_on_grid(w->value, grid);
}

void add_low_bit_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                            std::vector<KernelChoice>& out) {
  for (const lower::QuantGrid grid : {lower::QuantGrid::E4m3, lower::QuantGrid::Int8}) {
    if (!low_bit_eligible(graph, node, target, grid)) continue;
    const std::string variant(grid == lower::QuantGrid::Int8 ? kMatrixInt8 : kMatrixFp8);
    const auto& attrs = std::get<lower::ConvAttrs>(node.attrs);
    const lower::Dims result = lower::conv_result_dims(graph.tensors[node.outputs[0]].dims, attrs.epilogue);
    const auto tiles = static_cast<std::uint32_t>((result[1] + 15) / 16);
    const std::uint64_t pixels =
        static_cast<std::uint64_t>(result[2]) * static_cast<std::uint64_t>(result[3]);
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
}

std::optional<LowBitBlobs> low_bit_blobs(const lower::Tensor& weights, const lower::Tensor* bias,
                                         lower::QuantGrid grid, float in_scale, std::uint32_t cin_padded,
                                         std::uint32_t cout_padded) {
  std::vector<std::uint8_t> bytes;
  std::vector<float> scale;
  if (grid == lower::QuantGrid::Int8) {
    auto recovered = lower::recover_int8_weights(weights.value);
    if (!recovered) return std::nullopt;
    bytes = std::move(recovered->bytes);
    scale = std::move(recovered->scale);
  } else {
    auto recovered = lower::recover_fp8_weights(weights.value);
    if (!recovered) return std::nullopt;
    bytes = std::move(recovered->bytes);
    scale = std::move(recovered->scale);
  }
  return LowBitBlobs{.weights = matrix_weights_fp8(weights.dims, bytes, cin_padded, cout_padded),
                     .bias = fp8_bias_and_scales(bias, scale, in_scale, cout_padded)};
}

}  // namespace kirari::gpu::vk::net::detail
