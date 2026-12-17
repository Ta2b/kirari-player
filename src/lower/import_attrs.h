// Translation of ONNX attributes into typed IR attributes (internal to the import).
#pragma once

#include <cstdint>
#include <expected>
#include <optional>
#include <string_view>

#include "core/types.h"
#include "lower/ir.h"
#include "lower/onnx_model.h"

namespace kirari::lower::detail {

struct ImportedAttrs {
  Attrs attrs;
  // Old opsets: axes or split passed as an attribute become input 1, so that the IR only knows the recent
  // form.
  std::optional<Value> input_from_attr;
};

std::expected<ImportedAttrs, Refusal> import_attrs(OpKind op, const onnx::Node& node, std::int64_t opset);

std::expected<DataType, Refusal> data_type_of(std::int32_t onnx_type, std::string_view where);
std::expected<Value, Refusal> tensor_value(const onnx::Tensor& tensor);

// Value of a Constant node (value, value_float(s), value_int(s)).
std::expected<Value, Refusal> constant_value(const onnx::Node& node);

}  // namespace kirari::lower::detail
