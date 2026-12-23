// The graph is read by read_onnx_graph (lower's decoder); the outputs are rewritten at the protobuf level.
// Field numbers of onnx.proto (ONNX 1.19.1): GraphProto.output = 12; ValueInfoProto.name = 1, .type = 2;
// TypeProto.tensor_type = 1; TypeProto.Tensor.elem_type = 1.
#include "onnx/onnx_outputs.h"

#include <algorithm>
#include <format>
#include <optional>
#include <string_view>
#include <utility>

#include "onnx/onnx_build.h"
#include "onnx/onnx_split.h"
#include "onnx/protobuf_fields.h"

namespace kirari::onnx {
namespace {

using protobuf::Fields;
using protobuf::put_delimited;
using protobuf::RawField;

constexpr std::uint32_t kGraphOutput = 12;

}  // namespace

std::expected<std::vector<std::byte>, Refusal> with_outputs(std::span<const std::byte> model,
                                                            std::span<const OnnxOutput> outputs) {
  auto read = read_onnx_graph(model);
  if (!read) return std::unexpected(std::move(read.error()));
  const auto produces = [&](std::string_view name) {
    return std::ranges::any_of(
        read->nodes, [&](const OnnxFullNode& node) { return std::ranges::contains(node.outputs, name); });
  };
  for (const OnnxOutput& output : outputs) {
    if (!produces(output.name))
      return std::unexpected(
          Refusal{RefusalCode::ModelMismatch, std::format("ONNX: no node produces \"{}\"", output.name)});
  }
  auto graph = onnx_graph_field(model);
  if (!graph) return std::unexpected(std::move(graph.error()));

  // The graph without its outputs, then the new ones, at the end (the field order is free).
  std::vector<std::byte> new_graph;
  new_graph.reserve(graph->size() + 256);
  Fields graph_fields(*graph);
  RawField field;
  while (graph_fields.next(field)) {
    if (field.number != kGraphOutput) new_graph.insert(new_graph.end(), field.raw.begin(), field.raw.end());
  }
  for (const OnnxOutput& output : outputs)
    put_delimited(new_graph, kGraphOutput, onnx_build::value_info(output.name, output.elem_type, {}).data());

  // The model with this graph in place of the old one, the rest as is and in the same order.
  return protobuf::with_graph(model, new_graph);
}

}  // namespace kirari::onnx
