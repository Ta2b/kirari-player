// Reading an ONNX graph more closely (attributes, constants) and extracting a piece of it: enough to cut RIFE
// into six small models (rife_split.h). The graph is decoded by lower's decoder (lower/onnx_model.h); the
// piece's nodes and weights are copied byte for byte.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/types.h"

namespace kirari::onnx {

// A node attribute, its integer or text values only (floats and tensors are not used for the checks).
struct OnnxAttribute {
  std::string name;
  std::optional<std::int64_t> integer;
  std::optional<std::string> text;
};

struct OnnxFullNode {
  std::string name;
  std::string op_type;
  std::vector<std::string> inputs;
  std::vector<std::string> outputs;
  std::vector<OnnxAttribute> attributes;
  // The Constant node: the values of its tensor, in double (32- or 16-bit floats); empty otherwise.
  std::vector<double> constant;

  const OnnxAttribute* attribute(std::string_view attribute_name) const;
  // True if this Resize has no filter before sampling: the "antialias" attribute (opset 18) filters a
  // downscale, which the kernels do not redo. Absent or 0.
  bool resize_without_antialias() const;
};

struct OnnxGraph {
  std::vector<OnnxFullNode> nodes;
  // Floating values of the graph's constant tensors (Constant nodes and initializers of at most
  // kMaxConstantElements values), by tensor name.
  std::map<std::string, std::vector<double>, std::less<>> constants;
  std::vector<std::string> outputs;  // names of the main graph's outputs, in order
  bool has_subgraphs = false;        // a node attribute carries a graph (If, Loop…)
};

// Enough for the largest constant a guard compares: the 5 × 5 blur of TemporalFix's four feature channels.
inline constexpr std::size_t kMaxConstantElements = 100;

// The model's "graph" field, as is (bytes of the GraphProto). Refused: ModelUnreadable (malformed protobuf,
// no graph). Shared with onnx_outputs.
std::expected<std::span<const std::byte>, Refusal> onnx_graph_field(std::span<const std::byte> model);

// The main graph. Refused: ModelUnreadable (what lower's decoder cannot read), ModelMismatch (external
// weights, sparse initializers, a type outside the decoder's subset).
std::expected<OnnxGraph, Refusal> read_onnx_graph(std::span<const std::byte> model);

// A tensor at the boundary of a piece: name, ONNX type (10: FLOAT16) and shape.
struct SplitTensor {
  std::string name;
  std::int32_t elem_type = 10;
  std::vector<std::int64_t> dims;  // empty: shape left to the consumer (outputs); -1: free dimension
};

// The model reduced to the nodes that lead from inputs to outputs: graph inputs = inputs (given shapes),
// outputs = outputs, Constant nodes and initializers kept as long as they serve. The model's other fields
// (version, operator sets) remain. Refused: ModelUnreadable, ModelMismatch (an output is produced by no node,
// a node of the piece reads a tensor that is neither an input, nor a constant, nor produced; external
// weights, sparse initializers, nested graphs: not carried over).
std::expected<std::vector<std::byte>, Refusal> extract_subgraph(std::span<const std::byte> model,
                                                                std::span<const SplitTensor> inputs,
                                                                std::span<const SplitTensor> outputs,
                                                                std::string_view graph_name);

// A piece to cut: the name of its graph, its inputs and its outputs.
struct SplitPiece {
  std::string name;
  std::vector<SplitTensor> inputs;
  std::vector<SplitTensor> outputs;
};

// extract_subgraph for each piece, in order, the model decoded only once: decoding a RIFE takes longer than
// cutting it. Refused: the first piece that is.
std::expected<std::vector<std::vector<std::byte>>, Refusal> extract_subgraphs(
    std::span<const std::byte> model, std::span<const SplitPiece> pieces);

}  // namespace kirari::onnx
