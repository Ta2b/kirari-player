// Tools shared by the shape rules and the computations of the operations (internal to the module).
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <span>
#include <string_view>
#include <variant>
#include <vector>

#include "core/types.h"
#include "lower/ir.h"
#include "lower/ops.h"

namespace kirari::lower::detail {

std::unexpected<Refusal> shape_error(const Node& node, std::string_view detail);
std::unexpected<Refusal> graph_error(const Node& node, std::string_view detail);
// A construction that is valid in ONNX, but outside the subset whose meaning is certain.
std::unexpected<Refusal> unsupported_error(const Node& node, std::string_view detail);

template <class A>
std::expected<const A*, Refusal> attrs_of(const Node& node) {
  const A* attrs = std::get_if<A>(&node.attrs);
  if (attrs == nullptr) return graph_error(node, "attributes of another operator");
  return attrs;
}

inline bool present(std::span<const Operand> in, std::size_t index) {
  return index < in.size() && in[index].dims != nullptr;
}

// Integers or floats of an input known before execution (shape, axes, scales…).
std::expected<std::vector<std::int64_t>, Refusal> const_ints(const Node& node, std::span<const Operand> in,
                                                             std::size_t index, std::string_view what);
std::expected<std::vector<float>, Refusal> const_floats(const Node& node, std::span<const Operand> in,
                                                        std::size_t index, std::string_view what);

// Possibly negative axis brought into [0, rank).
std::expected<std::size_t, Refusal> normalize_axis(const Node& node, std::int64_t axis, std::size_t rank);

// Numpy-style multidirectional broadcasting.
std::expected<Dims, Refusal> broadcast_dims(const Node& node, const Dims& a, const Dims& b);

std::expected<void, Refusal> expect_float(const Node& node, const Operand& operand, std::string_view what);
// Optional input absent, or present with this type.
std::expected<void, Refusal> expect_type_if_present(const Node& node, std::span<const Operand> in,
                                                    std::size_t index, DataType type, std::string_view what);
std::expected<void, Refusal> expect_rank(const Node& node, const Dims& dims, std::size_t rank,
                                         std::string_view what);

// Element stride of each axis, in row order.
std::vector<std::size_t> row_strides(const Dims& dims);
// Stride of an operand in the output space where it broadcasts: 0 on broadcast axes.
std::vector<std::size_t> broadcast_strides(const Dims& operand, const Dims& out);
// Linear position of (a, b, c, e) in a rank-4 shape.
inline std::size_t at4(const Dims& d, std::int64_t a, std::int64_t b, std::int64_t c, std::int64_t e) {
  return static_cast<std::size_t>((((((a * d[1]) + b) * d[2]) + c) * d[3]) + e);
}

Value make_output(const OutputInfo& info);

// Known operands of values already computed (nullptr: input absent).
std::vector<Operand> operands_of(std::span<const Value* const> values);

// Walks the multi-indices of a shape in row order; fn(index, linear position).
template <class Fn>
void for_each_index(const Dims& dims, Fn&& fn) {
  const std::size_t count = [&] {
    std::size_t n = 1;
    for (const std::int64_t d : dims) n *= static_cast<std::size_t>(d);
    return n;
  }();
  std::vector<std::int64_t> index(dims.size(), 0);
  for (std::size_t pos = 0; pos < count; ++pos) {
    fn(std::span<const std::int64_t>(index), pos);
    for (std::size_t axis = dims.size(); axis-- > 0;) {
      if (++index[axis] < dims[axis]) break;
      index[axis] = 0;
    }
  }
}

// Output whose every element copies in at index source[k]; kFill gives fill.
inline constexpr std::size_t kFill = static_cast<std::size_t>(-1);
Value gather_elements(const Value& in, const OutputInfo& out, std::span<const std::size_t> source,
                      float fill = 0.0F);

// For each element of out = DepthToSpace(x) (blocks of b × b pixels, mode order), its index in x.
std::vector<std::size_t> depth_to_space_source(const Dims& x, const Dims& out, std::int64_t b,
                                               BlockMode mode);

}  // namespace kirari::lower::detail
