// Tools on IR values and graphs: sizes, names, neighborhood, compaction.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "lower/ir.h"

namespace kirari::lower {

// Bounds of any known shape: beyond them, inference refuses.
inline constexpr std::int64_t kMaxDim = std::int64_t{1} << 24;
inline constexpr std::uint64_t kMaxElements = std::uint64_t{1} << 32;
inline constexpr std::size_t kMaxRank = 8;

inline constexpr std::size_t kNoNode = std::numeric_limits<std::size_t>::max();

std::string_view name(DataType type);
std::size_t element_size(DataType type);

// Product of the dimensions; the dimensions are assumed known and bounded.
std::size_t element_count(const Dims& dims);
// Rank, dimensions and element count within the bounds above.
bool bounded_dims(const Dims& dims);
std::string format_dims(const Dims& dims);

// Value of the given shape, filled with zeros.
Value make_value(DataType type, Dims dims);
std::size_t value_size(const Value& value);  // number of stored elements

// Bytes taken by a tensor in its layout (Nhwc16 counts the padding).
std::uint64_t storage_bytes(const Tensor& tensor);
std::int64_t align_up(std::int64_t value, std::int64_t alignment);

TensorId add_tensor(Graph& graph, Tensor tensor);
std::optional<TensorId> find_tensor(const Graph& graph, std::string_view name);
bool is_graph_output(const Graph& graph, TensorId id);
bool is_graph_input(const Graph& graph, TensorId id);

// For each tensor, the nodes that read it (indices in graph.nodes).
std::vector<std::vector<std::size_t>> consumers(const Graph& graph);
// For each tensor, the node that writes it, or kNoNode.
std::vector<std::size_t> producers(const Graph& graph);

// The leading nodes that read no graph input, even through others, and write no graph output: their values
// are the same at every run (constant_nodes_first puts them there). An engine runs them once.
std::size_t constant_prefix(const Graph& graph);

// A new constant, named after `base`.
TensorId add_constant(Graph& graph, const std::string& base, Value value);

// The value of the constant that is input `index` of the node, or nullptr (absent, optional or computed).
const Value* constant_operand(const Graph& graph, const Node& node, std::size_t index);

// Producers and readers of tensors, built at first need and rebuilt after invalidate(): a pass that examines
// many candidates without changing anything does not rebuild the whole graph for each. To invalidate as soon
// as the graph changes (node removed or rewired, tensor added).
class GraphIndex {
 public:
  explicit GraphIndex(const Graph& graph) : graph_(&graph) {}
  void invalidate() { fresh_ = false; }
  // The node that writes id, or kNoNode.
  std::size_t producer(TensorId id);
  // The nodes that read id, once each.
  std::span<const std::size_t> readers(TensorId id);
  // The single reader of id, if it reads it only once and id is not a graph output.
  std::optional<std::size_t> sole_reader(TensorId id);

 private:
  void refresh();
  const Graph* graph_;
  bool fresh_ = false;
  std::vector<std::size_t> producers_;
  std::vector<std::size_t> offsets_;  // readers of t: readers_[offsets_[t] .. offsets_[t + 1])
  std::vector<std::size_t> readers_;
};

// Replaces from with to in the inputs of all nodes.
void replace_uses(Graph& graph, TensorId from, TensorId to);

// Removes the tensors that no node and no interface references, and renumbers.
void compact(Graph& graph);

// Checks the identifiers, the uniqueness of producers, the topological order, the consistency of constants
// and that every input appears in the interface.
std::expected<void, Refusal> validate(const Graph& graph);

}  // namespace kirari::lower
