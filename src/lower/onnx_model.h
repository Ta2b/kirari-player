// Subset of an ONNX ModelProto, as read by read_onnx().
//
// These structures copy the file without interpreting it: operators, opsets and attributes stay ONNX strings
// and numbers. The import (import.h) then translates them into the internal representation.
#pragma once

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"

namespace kirari::lower::onnx {

// TensorProto.DataType values read by the decoder; the others are refused.
inline constexpr std::int32_t kFloat = 1;
inline constexpr std::int32_t kInt8 = 3;
inline constexpr std::int32_t kInt32 = 6;
inline constexpr std::int32_t kInt64 = 7;
inline constexpr std::int32_t kBool = 9;  // types and Cast only: lived as I64, 0 or 1
inline constexpr std::int32_t kFloat16 = 10;

// A decoded TensorProto. Floats (FLOAT, FLOAT16) go into floats, integers (INT64, INT32, INT8) into ints; the
// conversion from FLOAT16 is exact.
struct Tensor {
  std::string name;
  std::int32_t data_type = 0;
  std::vector<std::int64_t> dims;
  std::vector<float> floats;
  std::vector<std::int64_t> ints;
};

// Values of AttributeProto.AttributeType.
enum class AttributeType : std::uint8_t {
  Undefined = 0,
  Float = 1,
  Int = 2,
  String = 3,
  Tensor = 4,
  Graph = 5,
  Floats = 6,
  Ints = 7,
  Strings = 8,
  Tensors = 9,
  Graphs = 10,
  SparseTensor = 11,
  SparseTensors = 12,
  TypeProto = 13,
  TypeProtos = 14,
};

struct Attribute {
  std::string name;
  AttributeType type = AttributeType::Undefined;
  float f = 0.0F;
  std::int64_t i = 0;
  std::string s;
  std::vector<Tensor> tensors;  // t for Tensor, tensors for Tensors
  std::vector<float> floats;
  std::vector<std::int64_t> ints;
  std::vector<std::string> strings;
};

// The default domain of operators: empty or "ai.onnx".
inline bool is_default_domain(std::string_view domain) {
  return domain.empty() || domain == "ai.onnx";
}

struct Node {
  std::string name;
  std::string op_type;
  std::string domain;               // empty or "ai.onnx": default domain
  std::vector<std::string> inputs;  // "": optional input absent
  std::vector<std::string> outputs;
  std::vector<Attribute> attributes;

  // The attribute of this name; nullptr if it is missing.
  const Attribute* attribute(std::string_view attribute_name) const {
    for (const Attribute& attr : attributes)
      if (attr.name == attribute_name) return &attr;
    return nullptr;
  }
};

// Declared shape of an input or output. A symbolic dimension is -1 and keeps its name in symbols; has_shape
// is false if the rank is unknown.
struct ValueInfo {
  std::string name;
  std::int32_t elem_type = 0;
  bool has_shape = false;
  std::vector<std::int64_t> dims;
  std::vector<std::string> symbols;
};

struct Graph {
  std::string name;
  std::vector<Node> nodes;
  std::vector<Tensor> initializers;
  std::vector<ValueInfo> inputs;
  std::vector<ValueInfo> outputs;
};

struct OpsetId {
  std::string domain;
  std::int64_t version = 0;
};

struct Model {
  std::int64_t ir_version = 0;
  std::string producer_name;
  std::string producer_version;
  std::vector<OpsetId> opsets;
  Graph graph;
};

// Decodes a ModelProto. Refuses malformed bytes (OnnxMalformed), external weights (OnnxExternalData) and
// types outside the subset (OnnxUnsupported).
std::expected<Model, Refusal> read_onnx(std::span<const std::byte> bytes);

// The declared inputs of the main graph, initializers excluded, and its outputs.
struct Interface {
  std::vector<ValueInfo> inputs;
  std::vector<ValueInfo> outputs;
};

// Read by the same rules as read_onnx without decoding the nodes nor the weights: external weights are not
// refused here (onnx_scan.h reads their locations).
std::expected<Interface, Refusal> read_onnx_interface(std::span<const std::byte> bytes);

}  // namespace kirari::lower::onnx
