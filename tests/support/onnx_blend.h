// A small synthetic ONNX model for the tests and the fuzzer, with RIFE v2's interface: input "input" 1 × 7 ×
// height × width (image a in RGB, image b, instant t), output "output" 1 × 3 × height × width, in fp16,
// height and width free and named. Its graph does the cross-fade a + (b − a) × t; it carries the producer
// metadata given by the test. Header only, included by relative path from tests/unit/<module>/ and
// tests/fuzz/; written with onnx/onnx_build.h, the protobuf writer of onnx/.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

#include "onnx/onnx_build.h"

namespace kirari::onnx::testing {

using onnx_build::Message;

// Field numbers of onnx.proto.
inline constexpr std::uint32_t kModelIrVersion = 1;
inline constexpr std::uint32_t kModelProducerName = 2;
inline constexpr std::uint32_t kModelProducerVersion = 3;
inline constexpr std::uint32_t kModelGraph = 7;
inline constexpr std::uint32_t kModelOpset = 8;
inline constexpr std::uint32_t kOpsetVersion = 2;
inline constexpr std::uint32_t kGraphNode = 1;
inline constexpr std::uint32_t kGraphName = 2;
inline constexpr std::uint32_t kGraphInitializer = 5;
inline constexpr std::uint32_t kGraphInput = 11;
inline constexpr std::uint32_t kGraphOutput = 12;
inline constexpr std::uint32_t kNodeInput = 1;
inline constexpr std::uint32_t kNodeOutput = 2;
inline constexpr std::uint32_t kNodeOpType = 4;
inline constexpr std::uint32_t kNodeAttribute = 5;
inline constexpr std::uint32_t kAttributeName = 1;
inline constexpr std::uint32_t kAttributeInt = 3;
inline constexpr std::uint32_t kAttributeType = 20;
inline constexpr std::uint32_t kAttributeTypeInt = 2;
inline constexpr std::uint32_t kTensorDims = 1;
inline constexpr std::uint32_t kTensorDataType = 2;
inline constexpr std::uint32_t kTensorName = 8;
inline constexpr std::uint32_t kTensorRawData = 9;
inline constexpr std::uint32_t kValueName = 1;
inline constexpr std::uint32_t kValueType = 2;
inline constexpr std::uint32_t kTypeTensor = 1;
inline constexpr std::uint32_t kTensorElemType = 1;
inline constexpr std::uint32_t kTensorShape = 2;
inline constexpr std::uint32_t kShapeDim = 1;
inline constexpr std::uint32_t kDimValue = 1;
inline constexpr std::uint32_t kDimParam = 2;
inline constexpr std::uint64_t kInt64 = 7;
inline constexpr std::uint64_t kFloat16 = 10;
// Split takes its sizes as an input since opset 13; IR 7 is that opset's.
inline constexpr std::uint64_t kIrVersion = 7;
inline constexpr std::uint64_t kOpset = 13;

// 1 × planes × height × width in fp16, height and width named.
inline Message planes_value(std::string_view name, std::uint64_t planes) {
  Message shape;
  shape.message(kShapeDim, Message().varint(kDimValue, 1))
      .message(kShapeDim, Message().varint(kDimValue, planes))
      .message(kShapeDim, Message().text(kDimParam, "height"))
      .message(kShapeDim, Message().text(kDimParam, "width"));
  Message tensor;
  tensor.varint(kTensorElemType, kFloat16).message(kTensorShape, shape);
  Message value;
  value.text(kValueName, name).message(kValueType, Message().message(kTypeTensor, tensor));
  return value;
}

inline Message node(std::string_view op, std::span<const std::string_view> inputs,
                    std::span<const std::string_view> outputs) {
  Message n;
  for (const std::string_view in : inputs) n.text(kNodeInput, in);
  for (const std::string_view out : outputs) n.text(kNodeOutput, out);
  n.text(kNodeOpType, op);
  return n;
}

inline std::vector<std::byte> blend_model(std::string_view producer_name, std::string_view producer_version) {
  // The sizes of the split: 3 planes of a, 3 of b, 1 of t, in little-endian int64.
  std::array<std::byte, 24> sizes{};
  for (std::size_t i = 0; i < 3; ++i) sizes[i * 8] = static_cast<std::byte>(i < 2 ? 3 : 1);
  Message split_sizes;
  split_sizes.varint(kTensorDims, 3)
      .varint(kTensorDataType, kInt64)
      .text(kTensorName, "split")
      .bytes(kTensorRawData, sizes);

  Message split = node("Split", std::array<std::string_view, 2>{"input", "split"},
                       std::array<std::string_view, 3>{"a", "b", "t"});
  split.message(kNodeAttribute, Message()
                                    .text(kAttributeName, "axis")
                                    .varint(kAttributeInt, 1)
                                    .varint(kAttributeType, kAttributeTypeInt));
  Message graph;
  graph.message(kGraphNode, split)
      .message(kGraphNode, node("Sub", std::array<std::string_view, 2>{"b", "a"},
                                std::array<std::string_view, 1>{"step"}))
      .message(kGraphNode, node("Mul", std::array<std::string_view, 2>{"step", "t"},
                                std::array<std::string_view, 1>{"part"}))
      .message(kGraphNode, node("Add", std::array<std::string_view, 2>{"a", "part"},
                                std::array<std::string_view, 1>{"output"}))
      .text(kGraphName, "blend")
      .message(kGraphInitializer, split_sizes)
      .message(kGraphInput, planes_value("input", 7))
      .message(kGraphOutput, planes_value("output", 3));
  Message model;
  model.varint(kModelIrVersion, kIrVersion)
      .text(kModelProducerName, producer_name)
      .text(kModelProducerVersion, producer_version)
      .message(kModelGraph, graph)
      .message(kModelOpset, Message().varint(kOpsetVersion, kOpset));
  return model.data();
}

}  // namespace kirari::onnx::testing
