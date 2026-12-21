// Table of IR operations: ONNX name, number of inputs and outputs, shape rule and FP32 reference computation.
//
// The shape rule and the computation share their validation: evaluate() first calls the rule, then computes
// on outputs already sized.
#pragma once

#include <cstddef>
#include <expected>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "lower/ir.h"

namespace kirari::lower {

// What the shape rule knows about an input. dims == nullptr: input absent. value is only set if the input is
// known before execution.
struct Operand {
  DataType type = DataType::F32;
  const Dims* dims = nullptr;
  const Value* value = nullptr;
};

struct OutputInfo {
  DataType type = DataType::F32;
  Dims dims;
};

using Inferred = std::expected<std::vector<OutputInfo>, Refusal>;
using Evaluated = std::expected<std::vector<Value>, Refusal>;

using InferFn = Inferred (*)(const Node&, std::span<const Operand>);
// The inputs are all known (nullptr: absent); outputs comes from the shape rule.
using EvalFn = Evaluated (*)(const Node&, std::span<const Value* const>, std::span<const OutputInfo>);

struct OpInfo {
  OpKind kind;
  std::string_view name;
  std::size_t min_inputs;
  std::size_t onnx_max_inputs;  // fusions may add some (Conv)
  std::size_t max_inputs;
  std::size_t min_outputs;
  std::size_t max_outputs;
  InferFn infer;
  EvalFn eval;
};

const OpInfo& op_info(OpKind op);
std::string_view name(OpKind op);
// Domain of the operators that only the import's own rewrites write (FakeQuantInt8, fused from a Q/DQ pair):
// a file that names them in the default domain is refused, as for any other unknown operator.
inline constexpr std::string_view kInternalDomain = "kirari.internal";
// The operator of an ONNX node: a standard one in the default domain, an internal one in kInternalDomain.
std::optional<OpKind> op_from_onnx(std::string_view op_type, bool internal = false);

// Shape rule of the node: checks the arity, then the bounds of the shapes produced.
Inferred infer_node(const Node& node, std::span<const Operand> inputs);

// Reference computation of the node on known values.
Evaluated evaluate(const Node& node, std::span<const Value* const> inputs);

}  // namespace kirari::lower
