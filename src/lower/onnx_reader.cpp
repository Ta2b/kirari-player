// ONNX decoder without dependencies, at the level of the protobuf wire format.
//
// Field numbers from onnx.proto (ONNX 1.17). Only fields declared as messages are re-read as protobuf: raw
// data and strings never are. The whole graph is decoded, and anything unexpected is refused rather than
// ignored.
#include <algorithm>
#include <format>
#include <limits>
#include <optional>
#include <utility>

#include "lower/graph.h"
#include "lower/onnx_model.h"
#include "lower/onnx_reader_detail.h"
#include "lower/protobuf.h"

namespace kirari::lower::onnx {
namespace {

using namespace detail;

std::expected<Node, Refusal> read_node(Bytes bytes) {
  Node node;
  auto ok = for_each_field(bytes, [&](const Field& field) -> std::expected<void, Refusal> {
    switch (field.number) {
      case 1:
        return push_string(field, node.inputs);
      case 2:
        return push_string(field, node.outputs);
      case 3:
        return read_string(field, node.name);
      case 4:
        return read_string(field, node.op_type);
      case 5: {
        if (field.wire != proto::WireType::Length) return proto::malformed("attribute: message expected");
        if (node.attributes.size() >= kMaxAttributes)
          return proto::malformed("too many attributes on a node");
        auto attr = read_attribute(field.bytes);
        if (!attr) return std::unexpected(attr.error());
        // Node::attribute takes the first one: a second "pads" would be ignored, where onnxruntime refuses.
        if (node.attribute(attr->name) != nullptr)
          return proto::malformed(std::format("attribute {} given twice", attr->name));
        node.attributes.push_back(std::move(*attr));
        return {};
      }
      case 7:
        return read_string(field, node.domain);
      default:
        return {};
    }
  });
  if (!ok) return std::unexpected(ok.error());
  return node;
}

std::expected<void, Refusal> read_dimension(Bytes bytes, ValueInfo& info) {
  std::int64_t value = -1;
  std::string symbol;
  auto ok = for_each_field(bytes, [&](const Field& field) -> std::expected<void, Refusal> {
    if (field.number == 1) {
      auto dim = proto::as_int64(field);
      if (!dim) return std::unexpected(dim.error());
      // Some exports (RIFE 4.26) write -1 for a dynamic dimension: it stays unknown, like a dimension without
      // a value. Any other negative value is refused.
      if (*dim < -1) return proto::malformed(std::format("{}: dimension {}", info.name, *dim));
      value = *dim;
    } else if (field.number == 2) {
      return read_string(field, symbol);
    }
    return {};
  });
  if (!ok) return ok;
  // A rank beyond kMaxRank is refused at import: the decoder says so from the dimension that exceeds it,
  // without accumulating millions of empty dimensions.
  if (info.dims.size() >= kMaxRank)
    return proto::malformed(std::format("{}: rank beyond {}", info.name, kMaxRank));
  info.dims.push_back(value);
  info.symbols.push_back(value >= 0 ? std::string{} : (symbol.empty() ? std::string{"?"} : symbol));
  return {};
}

std::expected<void, Refusal> read_tensor_type(Bytes bytes, ValueInfo& info) {
  return for_each_field(bytes, [&](const Field& field) -> std::expected<void, Refusal> {
    if (field.number == 1) {
      auto type = proto::as_int32(field);
      if (!type) return std::unexpected(type.error());
      info.elem_type = *type;
    } else if (field.number == 2) {
      if (field.wire != proto::WireType::Length) return proto::malformed("shape: message expected");
      info.has_shape = true;
      return for_each_field(field.bytes, [&](const Field& dim) -> std::expected<void, Refusal> {
        if (dim.number != 1) return {};
        if (dim.wire != proto::WireType::Length) return proto::malformed("dimension: message expected");
        return read_dimension(dim.bytes, info);
      });
    }
    return {};
  });
}

std::expected<ValueInfo, Refusal> read_value_info(Bytes bytes) {
  ValueInfo info;
  bool tensor_type = false;
  auto ok = for_each_field(bytes, [&](const Field& field) -> std::expected<void, Refusal> {
    if (field.number == 1) return read_string(field, info.name);
    if (field.number != 2) return {};
    if (field.wire != proto::WireType::Length) return proto::malformed("type: message expected");
    return for_each_field(field.bytes, [&](const Field& type) -> std::expected<void, Refusal> {
      if (type.number != 1) return {};
      if (type.wire != proto::WireType::Length) return proto::malformed("tensor type: message expected");
      tensor_type = true;
      return read_tensor_type(type.bytes, info);
    });
  });
  if (!ok) return std::unexpected(ok.error());
  if (!tensor_type) return unsupported(std::format("{}: only tensor inputs and outputs", info.name));
  return info;
}

std::expected<void, Refusal> push_value_info(const Field& field, std::vector<ValueInfo>& out) {
  if (field.wire != proto::WireType::Length) return proto::malformed("ValueInfoProto: message expected");
  if (out.size() >= kMaxValueInfos) return proto::malformed("too many inputs or outputs");
  auto info = read_value_info(field.bytes);
  if (!info) return std::unexpected(info.error());
  out.push_back(std::move(*info));
  return {};
}

std::expected<Graph, Refusal> read_graph(Bytes bytes) {
  Graph graph;
  auto ok = for_each_field(bytes, [&](const Field& field) -> std::expected<void, Refusal> {
    switch (field.number) {
      case 1: {
        if (field.wire != proto::WireType::Length) return proto::malformed("node: message expected");
        if (graph.nodes.size() >= kMaxNodes) return proto::malformed("too many nodes");
        auto node = read_node(field.bytes);
        if (!node) return std::unexpected(node.error());
        graph.nodes.push_back(std::move(*node));
        return {};
      }
      case 2:
        return read_string(field, graph.name);
      case 5:
        if (graph.initializers.size() >= kMaxInitializers) return proto::malformed("too many initializers");
        return push_tensor(field, graph.initializers);
      case 11:
        return push_value_info(field, graph.inputs);
      case 12:
        return push_value_info(field, graph.outputs);
      case 15:
        return unsupported("sparse initializers");
      default:
        return {};
    }
  });
  if (!ok) return std::unexpected(ok.error());
  return graph;
}

std::expected<OpsetId, Refusal> read_opset(Bytes bytes) {
  OpsetId opset;
  auto ok = for_each_field(bytes, [&](const Field& field) -> std::expected<void, Refusal> {
    if (field.number == 1) return read_string(field, opset.domain);
    if (field.number != 2) return {};
    auto version = proto::as_int64(field);
    if (!version) return std::unexpected(version.error());
    opset.version = *version;
    return {};
  });
  if (!ok) return std::unexpected(ok.error());
  return opset;
}

// The name of an initializer (TensorProto.name = 8), without its values.
std::expected<void, Refusal> push_tensor_name(const Field& field, std::vector<std::string>& names) {
  if (field.wire != proto::WireType::Length) return proto::malformed("tensor: message expected");
  if (names.size() >= kMaxInitializers) return proto::malformed("too many initializers");
  std::string name;
  auto ok = for_each_field(field.bytes, [&](const Field& part) -> std::expected<void, Refusal> {
    return part.number == 8 ? read_string(part, name) : std::expected<void, Refusal>{};
  });
  if (!ok) return ok;
  names.push_back(std::move(name));
  return {};
}

}  // namespace

std::expected<Interface, Refusal> read_onnx_interface(std::span<const std::byte> bytes) {
  const BudgetScope budget(bytes.size());
  Interface found;
  std::vector<std::string> initializers;
  bool has_graph = false;
  auto ok = for_each_field(bytes, [&](const Field& field) -> std::expected<void, Refusal> {
    if (field.number != 7) return {};
    if (field.wire != proto::WireType::Length) return proto::malformed("graph: message expected");
    if (has_graph) return proto::malformed("several graphs");
    has_graph = true;
    return for_each_field(field.bytes, [&](const Field& item) -> std::expected<void, Refusal> {
      if (item.number == 5) return push_tensor_name(item, initializers);
      if (item.number == 11) return push_value_info(item, found.inputs);
      if (item.number == 12) return push_value_info(item, found.outputs);
      return {};
    });
  });
  if (!ok) return std::unexpected(ok.error());
  if (!has_graph) return proto::malformed("ModelProto without a graph");
  std::erase_if(found.inputs,
                [&](const ValueInfo& input) { return std::ranges::contains(initializers, input.name); });
  return found;
}

std::expected<Model, Refusal> read_onnx(std::span<const std::byte> bytes) {
  const BudgetScope budget(bytes.size());
  Model model;
  bool has_graph = false;
  auto ok = for_each_field(bytes, [&](const Field& field) -> std::expected<void, Refusal> {
    switch (field.number) {
      case 1: {
        auto version = proto::as_int64(field);
        if (!version) return std::unexpected(version.error());
        model.ir_version = *version;
        return {};
      }
      case 2:
        return read_string(field, model.producer_name);
      case 3:
        return read_string(field, model.producer_version);
      case 7: {
        if (field.wire != proto::WireType::Length) return proto::malformed("graph: message expected");
        if (has_graph) return proto::malformed("several graphs");
        auto graph = read_graph(field.bytes);
        if (!graph) return std::unexpected(graph.error());
        model.graph = std::move(*graph);
        has_graph = true;
        return {};
      }
      case 8: {
        if (field.wire != proto::WireType::Length) return proto::malformed("opset: message expected");
        if (model.opsets.size() >= kMaxOpsets) return proto::malformed("too many operator domains");
        auto opset = read_opset(field.bytes);
        if (!opset) return std::unexpected(opset.error());
        model.opsets.push_back(std::move(*opset));
        return {};
      }
      default:
        return {};
    }
  });
  if (!ok) return std::unexpected(ok.error());
  if (!has_graph) return proto::malformed("ModelProto without a graph");
  return model;
}

}  // namespace kirari::lower::onnx
