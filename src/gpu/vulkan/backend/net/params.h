// Parameters of the IR nodes as the kernels read them: tensors seen at rank 4, convolution windows resolved
// (auto_pad), Resize scales, slices, padding, reduced axes. The rules are those of lower's interpreter
// (op_window.cpp, op_sample.cpp, op_slice.cpp, op_pixel.cpp), copied here because they are internal there;
// the tests of tests/unit/vk_backend compare each kernel with the interpreter.
#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <optional>
#include <vector>

#include "core/types.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {

// A tensor as net_tensor.glsl sees it (TDesc): rank 4, smaller ranks right-aligned.
struct Desc4 {
  std::uint32_t n = 1;
  std::uint32_t c = 1;
  std::uint32_t h = 1;
  std::uint32_t w = 1;
  std::uint32_t order = 0;  // 0 Nchw, 1 Nhwc16
  std::uint32_t cp = 1;     // stored channels (Nhwc16: multiple of 16)
  friend bool operator==(const Desc4&, const Desc4&) = default;
};

// K channels of a matrix convolution: those of x padded to 16 (CKP of the coopmat kernels). cp, the pixel
// stride, is wider when x is a channel slice of its parent (Lowerer::bind).
inline std::uint32_t ckp(const Desc4& x) {
  return (x.c + 15U) / 16U * 16U;
}

// A computed boolean (I64 coming out of a comparison, of Not or of And, or seen through Cast, Tile, Expand
// and shape changes): stored on the device as a float, 0 or 1 (type_code 0).
bool boolean_tensor(const lower::Graph& graph, lower::TensorId id);
// Refusal ShapeInvalid: unknown shape, rank above 4, or I64 integer that would reach a kernel (except a
// boolean).
std::expected<Desc4, Refusal> desc_of(const lower::Graph& graph, lower::TensorId id);
// An Nchw tensor of any rank seen flat (1, 1, 1, elements): net_strided.comp; desc_of's refusal outside the
// rank, and Nhwc16.
std::expected<Desc4, Refusal> flat_desc(const lower::Graph& graph, lower::TensorId id);
std::uint32_t type_code(const lower::Graph& graph, lower::TensorId id);  // 0 float, 1 float16
// A contiguous Nchw tensor of dims seen at rank 4 at most: neighbouring axes with the same flag (reduced or
// not, traversed or not) merged, those of size 1 removed; the view and one flag per kept axis. Empty beyond
// 4.
struct Collapsed {
  Desc4 desc;
  std::vector<bool> flags;
};
std::optional<Collapsed> collapse_axes(const lower::Dims& dims, const std::vector<bool>& flags);
// Rank of the logical axis in the rank-4 view of a tensor of rank rank; refusal outside [0, rank).
std::expected<std::uint32_t, Refusal> axis4(const lower::Node& node, std::int64_t axis, std::size_t rank);

// Window of a convolution or a pooling, start padding resolved.
struct Window {
  std::uint32_t kh = 1;
  std::uint32_t kw = 1;
  std::uint32_t sh = 1;
  std::uint32_t sw = 1;
  std::uint32_t dh = 1;
  std::uint32_t dw = 1;
  std::uint32_t pt = 0;
  std::uint32_t pl = 0;
};

std::expected<Window, Refusal> conv_window(const lower::Graph& graph, const lower::Node& node);
std::expected<Window, Refusal> conv_transpose_window(const lower::Graph& graph, const lower::Node& node);
std::expected<Window, Refusal> pool_window(const lower::Graph& graph, const lower::Node& node);

// Resize scales (height, width), computed like the interpreter.
std::expected<std::array<float, 2>, Refusal> resize_scales(const lower::Graph& graph,
                                                           const lower::Node& node);

struct SliceAxis {
  std::int64_t start = 0;
  std::int64_t step = 1;
  std::int64_t length = 0;
};
// One entry per input axis (logical rank).
std::expected<std::vector<SliceAxis>, Refusal> slice_plan(const lower::Graph& graph, const lower::Node& node);

// Start padding of each input axis (negative: cropping) and fill value.
std::expected<std::vector<std::int64_t>, Refusal> pad_begins(const lower::Graph& graph,
                                                             const lower::Node& node);
// Fill: 0 without a third input, otherwise a float constant; a computed value is refused.
std::expected<float, Refusal> pad_value(const lower::Graph& graph, const lower::Node& node);

// Axes reduced by ReduceMean, one flag per input axis; empty when the node does nothing
// (noop_with_empty_axes).
std::expected<std::vector<bool>, Refusal> reduced_axes(const lower::Graph& graph, const lower::Node& node);

// Integers or floats of a constant input of the node.
std::expected<std::vector<std::int64_t>, Refusal> const_ints(const lower::Graph& graph,
                                                             const lower::Node& node, std::size_t input);
std::expected<std::vector<float>, Refusal> const_floats(const lower::Graph& graph, const lower::Node& node,
                                                        std::size_t input);
bool has_input(const lower::Node& node, std::size_t input);
// The node's input input if it is constant; nullptr if it is missing or computed.
const lower::Tensor* constant_input(const lower::Graph& graph, const lower::Node& node, std::size_t input);

}  // namespace kirari::gpu::vk::net
