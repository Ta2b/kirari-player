// Reading and cutting an ONNX graph. The graph is decoded by lower's decoder (lower/onnx_model.h), the only
// one of the project: what the Vulkan lowering refuses, a split refuses too. The cut copies the kept nodes
// and initializers byte for byte; field numbers of onnx.proto (ONNX 1.19.1) used there: ModelProto.graph = 7;
// GraphProto.node = 1, .name = 2, .initializer = 5, .input = 11, .output = 12; ValueInfoProto.name = 1,
// .type = 2; TypeProto.tensor_type = 1; TypeProto.Tensor.elem_type = 1, .shape = 2; TensorShapeProto.dim = 1;
// Dimension.dim_value = 1, .dim_param = 2.
#include "onnx/onnx_split.h"

#include <algorithm>
#include <array>
#include <format>
#include <memory>
#include <set>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "lower/onnx_model.h"
#include "onnx/onnx_scan.h"
#include "onnx/protobuf_fields.h"

namespace kirari::onnx {
namespace {

using protobuf::Bytes;
using protobuf::Fields;
using protobuf::malformed;
using protobuf::put_delimited;
using protobuf::put_varint;
using protobuf::RawField;

using protobuf::kModelGraph;
using protobuf::with_graph;
constexpr std::uint32_t kGraphNode = 1;
constexpr std::uint32_t kGraphName = 2;
constexpr std::uint32_t kGraphInitializer = 5;
constexpr std::uint32_t kGraphInput = 11;
constexpr std::uint32_t kGraphOutput = 12;

Bytes as_bytes(std::string_view text) {
  return {reinterpret_cast<const std::byte*>(text.data()), text.size()};
}

std::expected<lower::onnx::Model, Refusal> decode(Bytes model) {
  auto decoded = lower::onnx::read_onnx(model);
  if (!decoded) return std::unexpected(decoder_refusal(std::move(decoded.error())));
  return decoded;
}

// The values of a small floating (32 or 16 bits) or 64-bit integer tensor, of at most kMaxConstantElements
// elements; empty otherwise.
std::vector<double> small_values(const lower::onnx::Tensor& tensor) {
  namespace ox = lower::onnx;
  std::uint64_t elements = 1;
  for (const std::int64_t dim : tensor.dims) {
    if (dim <= 0 || static_cast<std::uint64_t>(dim) > kMaxConstantElements / elements) return {};
    elements *= static_cast<std::uint64_t>(dim);
  }
  std::vector<double> values;
  if (tensor.data_type == ox::kFloat || tensor.data_type == ox::kFloat16) {
    if (tensor.floats.size() != elements) return {};
    for (const float value : tensor.floats) values.push_back(static_cast<double>(value));
  } else if (tensor.data_type == ox::kInt64) {
    if (tensor.ints.size() != elements) return {};
    for (const std::int64_t value : tensor.ints) values.push_back(static_cast<double>(value));
  }
  return values;
}

// A node attribute, its integer or text value. An attribute without a declared type (older exports) keeps
// what it carries.
OnnxAttribute attribute_of(const lower::onnx::Attribute& attribute) {
  using lower::onnx::AttributeType;
  OnnxAttribute out{.name = attribute.name, .integer = std::nullopt, .text = std::nullopt};
  const bool untyped = attribute.type == AttributeType::Undefined;
  if (attribute.type == AttributeType::Int || (untyped && attribute.i != 0)) out.integer = attribute.i;
  if (attribute.type == AttributeType::String || (untyped && !attribute.s.empty())) out.text = attribute.s;
  return out;
}

bool carries_graph(const lower::onnx::Attribute& attribute) {
  return attribute.type == lower::onnx::AttributeType::Graph ||
         attribute.type == lower::onnx::AttributeType::Graphs;
}

// ValueInfoProto { name ; type { tensor_type { elem_type ; shape { dim { dim_value | dim_param }… } } } }.
std::vector<std::byte> value_info(const SplitTensor& tensor) {
  std::vector<std::byte> inner;
  put_varint(inner, (1U << 3U) | 0U);
  put_varint(inner, static_cast<std::uint64_t>(static_cast<std::uint32_t>(tensor.elem_type)));
  if (!tensor.dims.empty()) {
    std::vector<std::byte> shape;
    constexpr std::array<std::string_view, 4> kFree = {"batch", "channels", "height", "width"};
    for (std::size_t i = 0; i < tensor.dims.size(); ++i) {
      std::vector<std::byte> one;
      if (tensor.dims[i] < 0) {  // free: named by its rank, like onnx_build::value_info
        put_delimited(one, 2, as_bytes(i < kFree.size() ? kFree[i] : std::string_view("dim")));
      } else {
        put_varint(one, (1U << 3U) | 0U);
        put_varint(one, static_cast<std::uint64_t>(tensor.dims[i]));
      }
      put_delimited(shape, 1, one);
    }
    put_delimited(inner, 2, shape);
  }
  std::vector<std::byte> type;
  put_delimited(type, 1, inner);
  std::vector<std::byte> info;
  put_delimited(info, 1, as_bytes(tensor.name));
  put_delimited(info, 2, type);
  return info;
}

}  // namespace

std::expected<std::span<const std::byte>, Refusal> onnx_graph_field(std::span<const std::byte> model) {
  Fields fields(model);
  RawField field;
  std::optional<std::span<const std::byte>> graph;
  while (fields.next(field)) {
    if (field.number != kModelGraph || !field.delimited) continue;
    if (graph) return malformed("ONNX: two graph fields in the model");
    graph = field.payload;
  }
  if (!fields.ok()) return malformed("ONNX: malformed model protobuf");
  if (!graph) return malformed("ONNX: no main graph");
  return *graph;
}

const OnnxAttribute* OnnxFullNode::attribute(std::string_view attribute_name) const {
  const auto found = std::ranges::find(attributes, attribute_name, &OnnxAttribute::name);
  return found == attributes.end() ? nullptr : &*found;
}

bool OnnxFullNode::resize_without_antialias() const {
  const OnnxAttribute* antialias = attribute("antialias");
  return antialias == nullptr || (antialias->integer && *antialias->integer == 0);
}

std::expected<OnnxGraph, Refusal> read_onnx_graph(std::span<const std::byte> model) {
  auto decoded = decode(model);
  if (!decoded) return std::unexpected(std::move(decoded.error()));
  lower::onnx::Graph& graph = decoded->graph;
  OnnxGraph out;
  for (const lower::onnx::ValueInfo& output : graph.outputs)
    if (!output.name.empty()) out.outputs.push_back(output.name);
  for (const lower::onnx::Tensor& tensor : graph.initializers)
    if (std::vector<double> values = small_values(tensor); !values.empty())
      out.constants[tensor.name] = std::move(values);
  out.nodes.reserve(graph.nodes.size());
  for (lower::onnx::Node& source : graph.nodes) {
    OnnxFullNode node{.name = std::move(source.name),
                      .op_type = std::move(source.op_type),
                      .inputs = std::move(source.inputs),
                      .outputs = std::move(source.outputs),
                      .attributes = {},
                      .constant = {}};
    for (const lower::onnx::Attribute& attribute : source.attributes) {
      out.has_subgraphs = out.has_subgraphs || carries_graph(attribute);
      if (attribute.tensors.size() == 1) node.constant = small_values(attribute.tensors.front());
      node.attributes.push_back(attribute_of(attribute));
    }
    if (node.op_type == "Constant" && node.outputs.size() == 1 && !node.constant.empty())
      out.constants[node.outputs[0]] = node.constant;
    out.nodes.push_back(std::move(node));
  }
  return out;
}

namespace {

// A decoded model with the bytes of each node and initializer, from which pieces are cut. The model's bytes
// must outlive it.
struct Parts {
  struct Node {
    Bytes raw;  // the whole field, tag included
    const std::vector<std::string>* inputs;
    const std::vector<std::string>* outputs;
  };
  struct Initializer {
    Bytes raw;
    std::string_view name;
  };
  lower::onnx::Model decoded;
  std::vector<Node> nodes;
  std::vector<Initializer> initializers;
  std::unordered_map<std::string_view, std::size_t> producer;
  std::unordered_map<std::string_view, std::size_t> initializer;
};

// The decoder decides what is read; each decoded node and initializer is then paired with its bytes, in the
// order of the file.
std::expected<std::unique_ptr<const Parts>, Refusal> read_parts(std::span<const std::byte> model) {
  auto decoded = decode(model);
  if (!decoded) return std::unexpected(std::move(decoded.error()));
  auto parts = std::make_unique<Parts>();
  parts->decoded = std::move(*decoded);
  const lower::onnx::Graph& parsed = parts->decoded.graph;
  for (const lower::onnx::Node& node : parsed.nodes)
    if (std::ranges::any_of(node.attributes, carries_graph))
      return std::unexpected(Refusal{RefusalCode::FormatUnsupported, "ONNX: nested graphs unhandled"});
  auto graph = onnx_graph_field(model);
  if (!graph) return std::unexpected(std::move(graph.error()));

  std::vector<Parts::Node>& nodes = parts->nodes;
  std::vector<Parts::Initializer>& initializers = parts->initializers;
  Fields fields(*graph);
  RawField field;
  while (fields.next(field)) {
    if (!field.delimited) continue;
    if (field.number == kGraphNode) {
      if (nodes.size() >= parsed.nodes.size()) return malformed("ONNX: nodes the decoder did not read");
      const lower::onnx::Node& node = parsed.nodes[nodes.size()];
      nodes.push_back({.raw = field.raw, .inputs = &node.inputs, .outputs = &node.outputs});
    } else if (field.number == kGraphInitializer) {
      if (initializers.size() >= parsed.initializers.size())
        return malformed("ONNX: initializers the decoder did not read");
      initializers.push_back({.raw = field.raw, .name = parsed.initializers[initializers.size()].name});
    }
  }
  if (!fields.ok()) return malformed("ONNX: malformed graph protobuf");
  if (nodes.size() != parsed.nodes.size() || initializers.size() != parsed.initializers.size())
    return malformed("ONNX: graph read differently twice");
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    for (const std::string& name : *nodes[i].outputs) parts->producer.emplace(name, i);
  }
  for (std::size_t i = 0; i < initializers.size(); ++i) parts->initializer.emplace(initializers[i].name, i);
  return parts;
}

// The nodes and the initializers a piece keeps, by index.
struct Kept {
  std::vector<bool> nodes;
  std::vector<bool> initializers;
};

// From the piece's outputs going up to its inputs.
std::expected<Kept, Refusal> useful(const Parts& parts, const SplitPiece& piece) {
  std::set<std::string, std::less<>> stops;
  for (const SplitTensor& tensor : piece.inputs) stops.insert(tensor.name);
  Kept kept{.nodes = std::vector<bool>(parts.nodes.size(), false),
            .initializers = std::vector<bool>(parts.initializers.size(), false)};
  std::set<std::string, std::less<>> seen;
  std::vector<std::string> pending;
  for (const SplitTensor& tensor : piece.outputs) pending.push_back(tensor.name);
  while (!pending.empty()) {
    std::string name = std::move(pending.back());
    pending.pop_back();
    if (name.empty() || !seen.insert(name).second || stops.contains(name)) continue;
    if (const auto node = parts.producer.find(name); node != parts.producer.end()) {
      if (kept.nodes[node->second]) continue;
      kept.nodes[node->second] = true;
      for (const std::string& input : *parts.nodes[node->second].inputs) pending.push_back(input);
    } else if (const auto init = parts.initializer.find(name); init != parts.initializer.end()) {
      kept.initializers[init->second] = true;
    } else {
      return std::unexpected(Refusal{
          RefusalCode::FieldMissing,
          std::format("ONNX: \"{}\" is neither an input of the piece, nor a constant, nor produced", name)});
    }
  }
  for (const SplitTensor& tensor : piece.outputs) {
    if (stops.contains(tensor.name) || !parts.producer.contains(tensor.name))
      return std::unexpected(
          Refusal{RefusalCode::FieldMissing, std::format("ONNX: no node produces \"{}\"", tensor.name)});
  }
  return kept;
}

std::expected<std::vector<std::byte>, Refusal> cut(std::span<const std::byte> model, const Parts& parts,
                                                   const SplitPiece& piece) {
  auto kept = useful(parts, piece);
  if (!kept) return std::unexpected(std::move(kept.error()));
  std::vector<std::byte> graph;
  for (std::size_t i = 0; i < parts.nodes.size(); ++i) {
    if (kept->nodes[i]) graph.insert(graph.end(), parts.nodes[i].raw.begin(), parts.nodes[i].raw.end());
  }
  put_delimited(graph, kGraphName, as_bytes(piece.name));
  for (std::size_t i = 0; i < parts.initializers.size(); ++i) {
    const Bytes raw = parts.initializers[i].raw;
    if (kept->initializers[i]) graph.insert(graph.end(), raw.begin(), raw.end());
  }
  for (const SplitTensor& tensor : piece.inputs) put_delimited(graph, kGraphInput, value_info(tensor));
  for (const SplitTensor& tensor : piece.outputs) put_delimited(graph, kGraphOutput, value_info(tensor));
  return with_graph(model, graph);
}

}  // namespace

std::expected<std::vector<std::vector<std::byte>>, Refusal> extract_subgraphs(
    std::span<const std::byte> model, std::span<const SplitPiece> pieces) {
  auto parts = read_parts(model);
  if (!parts) return std::unexpected(std::move(parts.error()));
  std::vector<std::vector<std::byte>> models;
  models.reserve(pieces.size());
  for (const SplitPiece& piece : pieces) {
    auto made = cut(model, **parts, piece);
    if (!made) return std::unexpected(std::move(made.error()));
    models.push_back(std::move(*made));
  }
  return models;
}

std::expected<std::vector<std::byte>, Refusal> extract_subgraph(std::span<const std::byte> model,
                                                                std::span<const SplitTensor> inputs,
                                                                std::span<const SplitTensor> outputs,
                                                                std::string_view graph_name) {
  const SplitPiece piece{.name = std::string(graph_name),
                         .inputs = {inputs.begin(), inputs.end()},
                         .outputs = {outputs.begin(), outputs.end()}};
  auto models = extract_subgraphs(model, std::span(&piece, 1));
  if (!models) return std::unexpected(std::move(models.error()));
  return std::move(models->front());
}

}  // namespace kirari::onnx
