#include "lower/ops.h"

#include <array>
#include <format>

#include "lower/graph.h"
#include "lower/op_impl.h"
#include "lower/op_util.h"

namespace kirari::lower {
namespace {

using namespace detail;

constexpr std::size_t kMany = 4096;  // Concat, Split: bound of the variable arity

// One line per OpKind, in enumeration order (checked by op_info).
constexpr std::array<OpInfo, 59> kOps{{
    {OpKind::Conv, "Conv", 2, 3, 6, 1, 1, infer_conv, eval_conv},
    {OpKind::ConvTranspose, "ConvTranspose", 2, 3, 3, 1, 1, infer_conv_transpose, eval_conv_transpose},
    {OpKind::Add, "Add", 2, 2, 2, 1, 1, infer_binary, eval_binary},
    {OpKind::Sub, "Sub", 2, 2, 2, 1, 1, infer_binary, eval_binary},
    {OpKind::Mul, "Mul", 2, 2, 2, 1, 1, infer_binary, eval_binary},
    {OpKind::Div, "Div", 2, 2, 2, 1, 1, infer_binary, eval_binary},
    {OpKind::Mod, "Mod", 2, 2, 2, 1, 1, infer_binary, eval_binary},
    {OpKind::Relu, "Relu", 1, 1, 1, 1, 1, infer_unary, eval_unary},
    {OpKind::LeakyRelu, "LeakyRelu", 1, 1, 1, 1, 1, infer_unary, eval_unary},
    {OpKind::PRelu, "PRelu", 2, 2, 2, 1, 1, infer_binary, eval_binary},
    {OpKind::Sigmoid, "Sigmoid", 1, 1, 1, 1, 1, infer_unary, eval_unary},
    {OpKind::Tanh, "Tanh", 1, 1, 1, 1, 1, infer_unary, eval_unary},
    {OpKind::Clip, "Clip", 1, 3, 3, 1, 1, infer_unary, eval_unary},
    {OpKind::Cast, "Cast", 1, 1, 1, 1, 1, infer_unary, eval_unary},
    {OpKind::Identity, "Identity", 1, 1, 1, 1, 1, infer_unary, eval_unary},
    {OpKind::Concat, "Concat", 1, kMany, kMany, 1, 1, infer_concat, eval_concat},
    {OpKind::Split, "Split", 1, 2, 2, 1, kMany, infer_split, eval_split},
    {OpKind::Slice, "Slice", 3, 5, 5, 1, 1, infer_slice, eval_slice},
    {OpKind::Reshape, "Reshape", 2, 2, 2, 1, 1, infer_reshape, eval_reshape},
    {OpKind::Transpose, "Transpose", 1, 1, 1, 1, 1, infer_transpose, eval_transpose},
    {OpKind::Unsqueeze, "Unsqueeze", 2, 2, 2, 1, 1, infer_reshape, eval_reshape},
    {OpKind::Squeeze, "Squeeze", 1, 2, 2, 1, 1, infer_reshape, eval_reshape},
    {OpKind::Shape, "Shape", 1, 1, 1, 1, 1, infer_shape, eval_shape},
    {OpKind::Gather, "Gather", 2, 2, 2, 1, 1, infer_gather, eval_gather},
    {OpKind::DepthToSpace, "DepthToSpace", 1, 1, 1, 1, 1, infer_depth_to_space, eval_depth_to_space},
    {OpKind::SpaceToDepth, "SpaceToDepth", 1, 1, 1, 1, 1, infer_space_to_depth, eval_space_to_depth},
    {OpKind::Pad, "Pad", 2, 4, 4, 1, 1, infer_pad, eval_pad},
    {OpKind::Resize, "Resize", 1, 4, 4, 1, 1, infer_resize, eval_resize},
    {OpKind::GridSample, "GridSample", 2, 2, 2, 1, 1, infer_grid_sample, eval_grid_sample},
    {OpKind::ReduceMean, "ReduceMean", 1, 2, 2, 1, 1, infer_reduce, eval_reduce},
    {OpKind::AveragePool, "AveragePool", 1, 1, 1, 1, 1, infer_average_pool, eval_average_pool},
    {OpKind::Reciprocal, "Reciprocal", 1, 1, 1, 1, 1, infer_unary, eval_unary},
    {OpKind::Range, "Range", 3, 3, 3, 1, 1, infer_range, eval_range},
    {OpKind::Abs, "Abs", 1, 1, 1, 1, 1, infer_unary, eval_unary},
    {OpKind::Equal, "Equal", 2, 2, 2, 1, 1, infer_equal, eval_equal},
    {OpKind::Where, "Where", 3, 3, 3, 1, 1, infer_where, eval_where},
    {OpKind::Expand, "Expand", 2, 2, 2, 1, 1, infer_expand, eval_expand},
    {OpKind::ConstantOfShape, "ConstantOfShape", 1, 1, 1, 1, 1, infer_constant_of_shape,
     eval_constant_of_shape},
    {OpKind::CumSum, "CumSum", 2, 2, 2, 1, 1, infer_cum_sum, eval_cum_sum},
    {OpKind::ReduceSum, "ReduceSum", 1, 2, 2, 1, 1, infer_reduce, eval_reduce},
    {OpKind::ReduceL2, "ReduceL2", 1, 2, 2, 1, 1, infer_reduce, eval_reduce},
    {OpKind::Neg, "Neg", 1, 1, 1, 1, 1, infer_unary, eval_unary},
    {OpKind::Tile, "Tile", 2, 2, 2, 1, 1, infer_tile, eval_tile},
    {OpKind::Pow, "Pow", 2, 2, 2, 1, 1, infer_binary, eval_binary},
    {OpKind::Sin, "Sin", 1, 1, 1, 1, 1, infer_unary, eval_unary},
    {OpKind::Cos, "Cos", 1, 1, 1, 1, 1, infer_unary, eval_unary},
    {OpKind::Erf, "Erf", 1, 1, 1, 1, 1, infer_unary, eval_unary},
    {OpKind::Greater, "Greater", 2, 2, 2, 1, 1, infer_equal, eval_equal},
    {OpKind::Less, "Less", 2, 2, 2, 1, 1, infer_equal, eval_equal},
    {OpKind::GreaterOrEqual, "GreaterOrEqual", 2, 2, 2, 1, 1, infer_equal, eval_equal},
    {OpKind::And, "And", 2, 2, 2, 1, 1, infer_equal, eval_equal},
    {OpKind::Not, "Not", 1, 1, 1, 1, 1, infer_not, eval_not},
    {OpKind::MatMul, "MatMul", 2, 2, 2, 1, 1, infer_mat_mul, eval_mat_mul},
    {OpKind::Softmax, "Softmax", 1, 1, 1, 1, 1, infer_normalize, eval_normalize},
    {OpKind::LayerNormalization, "LayerNormalization", 2, 3, 3, 1, 1, infer_normalize, eval_normalize},
    {OpKind::InstanceNormalization, "InstanceNormalization", 3, 3, 3, 1, 1, infer_normalize, eval_normalize},
    {OpKind::LumaChroma, "LumaChroma", 2, 2, 2, 1, 1, infer_luma_chroma, eval_luma_chroma},
    {OpKind::QuantizeLinear, "QuantizeLinear", 2, 2, 3, 1, 1, infer_quantize, eval_quantize},
    {OpKind::DequantizeLinear, "DequantizeLinear", 2, 2, 3, 1, 1, infer_dequantize, eval_dequantize},
}};

constexpr bool table_in_order() {
  for (std::size_t k = 0; k < kOps.size(); ++k) {
    if (static_cast<std::size_t>(kOps[k].kind) != k) return false;
  }
  return true;
}
static_assert(table_in_order(), "kOps follows the order of OpKind");

// An OpKind outside the table (corrupted enumeration, badly written future pass) is no longer taken for an
// Identity: its line accepts no arity (min > max) and its rules refuse the node.
Inferred infer_unknown(const Node& node, std::span<const Operand> /*inputs*/) {
  return graph_error(node, "operator outside the table");
}
Evaluated eval_unknown(const Node& node, std::span<const Value* const> /*inputs*/,
                       std::span<const OutputInfo> /*outputs*/) {
  return graph_error(node, "operator outside the table");
}
constexpr OpInfo kUnknownOp{OpKind::Identity, "unknown", 1, 0, 0, 1, 0, infer_unknown, eval_unknown};

std::expected<void, Refusal> check_arity(const Node& node, std::span<const Operand> in) {
  const OpInfo& info = op_info(node.op);
  if (in.size() < info.min_inputs || in.size() > info.max_inputs) {
    return graph_error(
        node, std::format("{} inputs, {} to {} expected", in.size(), info.min_inputs, info.max_inputs));
  }
  for (std::size_t k = 0; k < info.min_inputs; ++k) {
    if (!present(in, k)) return graph_error(node, std::format("required input {} missing", k));
  }
  if (node.outputs.size() < info.min_outputs || node.outputs.size() > info.max_outputs) {
    return graph_error(node, std::format("{} outputs", node.outputs.size()));
  }
  return {};
}

std::expected<void, Refusal> check_output(const Node& node, const OutputInfo& out) {
  if (out.dims.size() > kMaxRank)
    return shape_error(node, std::format("rank {} beyond {}", out.dims.size(), kMaxRank));
  std::uint64_t count = 1;
  for (const std::int64_t dim : out.dims) {
    if (dim < 0 || dim > kMaxDim)
      return shape_error(node, std::format("dimension {} outside [0, 2^24]", dim));
    count *= static_cast<std::uint64_t>(dim);
    if (count > kMaxElements)
      return shape_error(node, std::format("output {} too large", format_dims(out.dims)));
  }
  return {};
}

}  // namespace

const OpInfo& op_info(OpKind op) {
  const auto index = static_cast<std::size_t>(op);
  return index < kOps.size() ? kOps[index] : kUnknownOp;
}

std::string_view name(OpKind op) {
  return op_info(op).name;
}

std::optional<OpKind> op_from_onnx(std::string_view op_type) {
  for (const OpInfo& info : kOps) {
    if (info.name == op_type && info.kind != OpKind::LumaChroma) return info.kind;
  }
  return std::nullopt;
}

Inferred infer_node(const Node& node, std::span<const Operand> inputs) {
  if (auto ok = check_arity(node, inputs); !ok) return std::unexpected(ok.error());
  auto outs = op_info(node.op).infer(node, inputs);
  if (!outs) return outs;
  if (outs->size() != node.outputs.size()) return graph_error(node, "inconsistent number of outputs");
  for (const OutputInfo& out : *outs) {
    if (auto ok = check_output(node, out); !ok) return std::unexpected(ok.error());
  }
  return outs;
}

Evaluated evaluate(const Node& node, std::span<const Value* const> inputs) {
  const std::vector<Operand> operands = operands_of(inputs);
  auto outs = infer_node(node, operands);
  if (!outs) return std::unexpected(outs.error());
  return op_info(node.op).eval(node, inputs, *outs);
}

}  // namespace kirari::lower
