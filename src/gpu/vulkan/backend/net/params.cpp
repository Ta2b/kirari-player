// Parameters of the IR nodes as the kernels read them; the contract is in params.h.
#include "gpu/vulkan/backend/net/params.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <numeric>
#include <string_view>
#include <variant>

#include "lower/graph.h"
#include "lower/ops.h"

namespace kirari::gpu::vk::net {
namespace {

std::unexpected<Refusal> node_refusal(const lower::Node& node, std::string_view detail) {
  return std::unexpected(
      Refusal{.code = RefusalCode::ShapeInvalid,
              .detail = std::format("{} {}: {}", lower::name(node.op), node.name, detail)});
}

std::uint32_t u32(std::int64_t value) {
  return static_cast<std::uint32_t>(value);
}

// SAME padding: the excess goes at the end (UPPER) or at the start (LOWER); op_window.cpp, same_pads.
std::int64_t same_begin(std::int64_t total, bool upper) {
  const std::int64_t small = total / 2;
  return upper ? small : total - small;
}

const lower::Tensor& input_tensor(const lower::Graph& graph, const lower::Node& node, std::size_t k) {
  return graph.tensors[node.inputs[k]];
}

template <class A>
std::expected<const A*, Refusal> attrs_of(const lower::Node& node) {
  const A* attrs = std::get_if<A>(&node.attrs);
  if (attrs == nullptr) return node_refusal(node, "attributes of another operator");
  return attrs;
}

bool in_range(std::int64_t v, std::int64_t lo) {
  return v >= lo && v <= lower::kMaxDim;
}

}  // namespace

// --- Descriptors and constants ---

bool boolean_tensor(const lower::Graph& graph, lower::TensorId id) {
  const lower::Tensor& t = graph.tensors[id];
  if (t.type != lower::DataType::I64 || t.kind == lower::TensorKind::Constant) return false;
  for (const lower::Node& node : graph.nodes) {
    if (std::ranges::find(node.outputs, id) == node.outputs.end()) continue;
    switch (node.op) {
      case lower::OpKind::Equal:
      case lower::OpKind::Less:
      case lower::OpKind::Greater:
      case lower::OpKind::GreaterOrEqual:
      case lower::OpKind::Not:
      case lower::OpKind::And:
        return true;
      case lower::OpKind::Cast:
      case lower::OpKind::Tile:
      case lower::OpKind::Expand:
      case lower::OpKind::Reshape:
      case lower::OpKind::Squeeze:
      case lower::OpKind::Unsqueeze:
      case lower::OpKind::Identity:
        return !node.inputs.empty() && node.inputs[0] != lower::kNoTensor &&
               boolean_tensor(graph, node.inputs[0]);
      default:
        return false;
    }
  }
  return false;
}

bool has_input(const lower::Node& node, std::size_t input) {
  return input < node.inputs.size() && node.inputs[input] != lower::kNoTensor;
}

const lower::Tensor* constant_input(const lower::Graph& graph, const lower::Node& node, std::size_t input) {
  if (!has_input(node, input)) return nullptr;
  const lower::Tensor& t = graph.tensors[node.inputs[input]];
  return t.kind == lower::TensorKind::Constant ? &t : nullptr;
}

std::expected<Desc4, Refusal> desc_of(const lower::Graph& graph, lower::TensorId id) {
  const lower::Tensor& t = graph.tensors[id];
  if (!t.known)
    return std::unexpected(Refusal{RefusalCode::ShapeInvalid, std::format("{}: unknown shape", t.name)});
  if (t.type == lower::DataType::I64 && !boolean_tensor(graph, id)) {
    return std::unexpected(
        Refusal{RefusalCode::ShapeInvalid, std::format("{}: I64 integers computed at run time", t.name)});
  }
  if (t.dims.size() > 4) {
    return std::unexpected(
        Refusal{RefusalCode::ShapeInvalid, std::format("{}: rank {}, 4 at most", t.name, t.dims.size())});
  }
  std::array<std::uint32_t, 4> d{1, 1, 1, 1};
  const std::size_t skip = 4 - t.dims.size();
  for (std::size_t k = 0; k < t.dims.size(); ++k) {
    if (t.dims[k] < 1) {
      return std::unexpected(Refusal{RefusalCode::ShapeInvalid, std::format("{}: empty dimension", t.name)});
    }
    d[skip + k] = u32(t.dims[k]);
  }
  Desc4 desc{.n = d[0], .c = d[1], .h = d[2], .w = d[3]};
  if (t.layout == lower::Layout::Nhwc16) {
    desc.order = 1;
    desc.cp = u32(lower::align_up(t.dims[1], 16));
  } else {
    desc.cp = desc.c;
  }
  return desc;
}

std::expected<Desc4, Refusal> flat_desc(const lower::Graph& graph, lower::TensorId id) {
  const lower::Tensor& t = graph.tensors[id];
  if (!t.known || (t.type == lower::DataType::I64 && !boolean_tensor(graph, id)) ||
      t.layout != lower::Layout::Nchw) {
    return std::unexpected(
        Refusal{RefusalCode::ShapeInvalid, std::format("{}: unknown shape, integers or Nhwc16", t.name)});
  }
  const std::size_t count = lower::element_count(t.dims);
  if (count == 0 || count > std::numeric_limits<std::uint32_t>::max())
    return std::unexpected(
        Refusal{RefusalCode::ShapeInvalid, std::format("{}: size outside the kernels", t.name)});
  const auto w = static_cast<std::uint32_t>(count);
  return Desc4{.n = 1, .c = 1, .h = 1, .w = w, .order = 0, .cp = 1};
}

std::optional<Collapsed> collapse_axes(const lower::Dims& dims, const std::vector<bool>& flags) {
  std::vector<std::int64_t> merged;
  std::vector<bool> kept;
  for (std::size_t k = 0; k < dims.size(); ++k) {
    if (dims[k] == 1) continue;
    if (!kept.empty() && kept.back() == flags[k]) {
      merged.back() *= dims[k];
    } else {
      merged.push_back(dims[k]);
      kept.push_back(flags[k]);
    }
  }
  if (merged.size() > 4) return std::nullopt;
  std::array<std::uint32_t, 4> d{1, 1, 1, 1};
  std::vector<bool> out(4, false);
  const std::size_t skip = 4 - merged.size();
  for (std::size_t k = 0; k < merged.size(); ++k) {
    d[skip + k] = u32(merged[k]);
    out[skip + k] = kept[k];
  }
  return Collapsed{.desc = {.n = d[0], .c = d[1], .h = d[2], .w = d[3], .order = 0, .cp = d[1]},
                   .flags = out};
}

std::uint32_t type_code(const lower::Graph& graph, lower::TensorId id) {
  switch (graph.tensors[id].type) {
    case lower::DataType::F16:
      return 1U;
    case lower::DataType::I8:
      return 2U;
    default:
      return 0U;
  }
}

std::expected<std::uint32_t, Refusal> axis4(const lower::Node& node, std::int64_t axis, std::size_t rank) {
  const auto r = static_cast<std::int64_t>(rank);
  const std::int64_t a = axis < 0 ? axis + r : axis;
  if (a < 0 || a >= r || rank > 4)
    return node_refusal(node, std::format("axis {} outside rank {}", axis, rank));
  return u32(a + 4 - r);
}

std::expected<std::vector<std::int64_t>, Refusal> const_ints(const lower::Graph& graph,
                                                             const lower::Node& node, std::size_t input) {
  if (!has_input(node, input)) return node_refusal(node, std::format("input {} missing", input));
  const lower::Tensor& t = input_tensor(graph, node, input);
  if (t.kind != lower::TensorKind::Constant || t.type != lower::DataType::I64) {
    return node_refusal(node, std::format("input {} ({}): constant integers expected", input, t.name));
  }
  return t.value.i;
}

std::expected<std::vector<float>, Refusal> const_floats(const lower::Graph& graph, const lower::Node& node,
                                                        std::size_t input) {
  if (!has_input(node, input)) return node_refusal(node, std::format("input {} missing", input));
  const lower::Tensor& t = input_tensor(graph, node, input);
  if (t.kind != lower::TensorKind::Constant || t.type == lower::DataType::I64) {
    return node_refusal(node, std::format("input {} ({}): constant floats expected", input, t.name));
  }
  return t.value.f;
}

// --- Windows of convolutions and pools ---

std::expected<Window, Refusal> conv_window(const lower::Graph& graph, const lower::Node& node) {
  auto attrs = attrs_of<lower::ConvAttrs>(node);
  if (!attrs) return std::unexpected(attrs.error());
  const lower::ConvAttrs& a = **attrs;
  const lower::Dims& x = input_tensor(graph, node, lower::kConvX).dims;
  const lower::Dims& w = input_tensor(graph, node, lower::kConvW).dims;
  // The shape the Conv computes: with a fused DepthToSpace, the node's output is b times larger, and auto_pad
  // SAME derived wrong padding from it (ArtCNN of 0.10.2: wrong image except for a quarter).
  const lower::Dims y = lower::conv_result_dims(graph.tensors[node.outputs[0]].dims, a.epilogue);
  if (x.size() != 4 || w.size() != 4 || y.size() != 4) return node_refusal(node, "rank 4 expected");
  Window win{.kh = u32(w[2]),
             .kw = u32(w[3]),
             .sh = u32(a.strides[0]),
             .sw = u32(a.strides[1]),
             .dh = u32(a.dilations[0]),
             .dw = u32(a.dilations[1])};
  std::array<std::int64_t, 2> begin{a.pads[0], a.pads[1]};
  for (std::size_t k = 0; k < 2; ++k) {
    const std::int64_t span = ((w[k + 2] - 1) * a.dilations[k]) + 1;
    if (a.auto_pad == lower::AutoPad::SameUpper || a.auto_pad == lower::AutoPad::SameLower) {
      const std::int64_t needed = ((y[k + 2] - 1) * a.strides[k]) + span - x[k + 2];
      begin[k] = same_begin(std::max<std::int64_t>(0, needed), a.auto_pad == lower::AutoPad::SameUpper);
    } else if (a.auto_pad == lower::AutoPad::Valid) {
      begin[k] = 0;
    }
    if (!in_range(begin[k], 0)) return node_refusal(node, "padding out of bounds");
  }
  win.pt = u32(begin[0]);
  win.pl = u32(begin[1]);
  return win;
}

std::expected<Window, Refusal> conv_transpose_window(const lower::Graph& graph, const lower::Node& node) {
  auto attrs = attrs_of<lower::ConvTransposeAttrs>(node);
  if (!attrs) return std::unexpected(attrs.error());
  const lower::ConvTransposeAttrs& a = **attrs;
  const lower::Dims& x = input_tensor(graph, node, 0).dims;
  const lower::Dims& w = input_tensor(graph, node, 1).dims;
  const lower::Dims& y = graph.tensors[node.outputs[0]].dims;
  if (x.size() != 4 || w.size() != 4 || y.size() != 4) return node_refusal(node, "rank 4 expected");
  Window win{.kh = u32(w[2]),
             .kw = u32(w[3]),
             .sh = u32(a.strides[0]),
             .sw = u32(a.strides[1]),
             .dh = u32(a.dilations[0]),
             .dw = u32(a.dilations[1])};
  const bool explicit_out = !a.output_shape.empty();
  const bool same = a.auto_pad == lower::AutoPad::SameUpper || a.auto_pad == lower::AutoPad::SameLower;
  std::array<std::int64_t, 2> begin{a.pads[0], a.pads[1]};
  for (std::size_t k = 0; k < 2; ++k) {
    const std::int64_t span = ((w[k + 2] - 1) * a.dilations[k]) + 1;
    const std::int64_t full = (a.strides[k] * (x[k + 2] - 1)) + a.output_padding[k] + span;
    if (explicit_out || same) {
      begin[k] = same_begin(full - y[k + 2], a.auto_pad == lower::AutoPad::SameUpper);
    } else if (a.auto_pad == lower::AutoPad::Valid) {
      begin[k] = 0;
    }
    if (!in_range(begin[k], 0)) return node_refusal(node, "padding out of bounds");
  }
  win.pt = u32(begin[0]);
  win.pl = u32(begin[1]);
  return win;
}

std::expected<Window, Refusal> pool_window(const lower::Graph& graph, const lower::Node& node) {
  auto attrs = attrs_of<lower::PoolAttrs>(node);
  if (!attrs) return std::unexpected(attrs.error());
  const lower::PoolAttrs& a = **attrs;
  const lower::Dims& x = input_tensor(graph, node, 0).dims;
  const lower::Dims& y = graph.tensors[node.outputs[0]].dims;
  if (x.size() != 4 || y.size() != 4) return node_refusal(node, "rank 4 expected");
  Window win{
      .kh = u32(a.kernel[0]), .kw = u32(a.kernel[1]), .sh = u32(a.strides[0]), .sw = u32(a.strides[1])};
  std::array<std::int64_t, 2> begin{a.pads[0], a.pads[1]};
  for (std::size_t k = 0; k < 2; ++k) {
    if (a.auto_pad == lower::AutoPad::SameUpper || a.auto_pad == lower::AutoPad::SameLower) {
      const std::int64_t needed = ((y[k + 2] - 1) * a.strides[k]) + a.kernel[k] - x[k + 2];
      if (needed < 0) return node_refusal(node, "auto_pad SAME with a stride larger than the kernel");
      begin[k] = same_begin(needed, a.auto_pad == lower::AutoPad::SameUpper);
    } else if (a.auto_pad == lower::AutoPad::Valid) {
      begin[k] = 0;
    }
    if (!in_range(begin[k], 0)) return node_refusal(node, "padding out of bounds");
  }
  win.pt = u32(begin[0]);
  win.pl = u32(begin[1]);
  return win;
}

// --- Resizes, slices and padding ---

std::expected<std::array<float, 2>, Refusal> resize_scales(const lower::Graph& graph,
                                                           const lower::Node& node) {
  const lower::Dims& x = input_tensor(graph, node, 0).dims;
  const lower::Dims& y = graph.tensors[node.outputs[0]].dims;
  const std::size_t rank = x.size();
  if (rank < 2 || y.size() != rank) return node_refusal(node, "rank 2 at least");
  auto attrs = attrs_of<lower::ResizeAttrs>(node);
  if (!attrs) return std::unexpected(attrs.error());
  std::vector<std::size_t> axes;
  for (const std::int64_t axis : (*attrs)->axes) {
    const std::int64_t at = axis < 0 ? axis + static_cast<std::int64_t>(rank) : axis;
    if (at < 0 || at >= static_cast<std::int64_t>(rank)) return node_refusal(node, "axis outside the rank");
    axes.push_back(static_cast<std::size_t>(at));
  }
  if (axes.empty()) {
    axes.resize(rank);
    std::iota(axes.begin(), axes.end(), std::size_t{0});
  }
  std::vector<float> scales(rank, 1.0F);
  const bool has_scales = has_input(node, 2) && !input_tensor(graph, node, 2).value.f.empty();
  if (has_scales) {
    auto given = const_floats(graph, node, 2);
    if (!given) return std::unexpected(given.error());
    if (given->size() != axes.size()) return node_refusal(node, "one scale per axis");
    for (std::size_t k = 0; k < axes.size(); ++k) scales[axes[k]] = (*given)[k];
  } else {
    for (const std::size_t axis : axes)
      scales[axis] = static_cast<float>(y[axis]) / static_cast<float>(x[axis]);
  }
  for (const float scale : scales) {
    if (!std::isfinite(scale) || scale <= 0.0F) return node_refusal(node, std::format("scale {}", scale));
  }
  return std::array<float, 2>{scales[rank - 2], scales[rank - 1]};
}

std::expected<std::vector<SliceAxis>, Refusal> slice_plan(const lower::Graph& graph,
                                                          const lower::Node& node) {
  const lower::Dims& dims = input_tensor(graph, node, 0).dims;
  auto starts = const_ints(graph, node, 1);
  auto ends = const_ints(graph, node, 2);
  if (!starts) return std::unexpected(starts.error());
  if (!ends) return std::unexpected(ends.error());
  std::vector<std::int64_t> axes(starts->size());
  std::iota(axes.begin(), axes.end(), std::int64_t{0});
  std::vector<std::int64_t> steps(starts->size(), 1);
  if (has_input(node, 3)) {
    auto given = const_ints(graph, node, 3);
    if (!given) return std::unexpected(given.error());
    axes = std::move(*given);
  }
  if (has_input(node, 4)) {
    auto given = const_ints(graph, node, 4);
    if (!given) return std::unexpected(given.error());
    steps = std::move(*given);
  }
  if (ends->size() != starts->size() || axes.size() != starts->size() || steps.size() != starts->size()) {
    return node_refusal(node, "starts, ends, axes and steps of different lengths");
  }
  std::vector<SliceAxis> plan(dims.size());
  for (std::size_t k = 0; k < dims.size(); ++k) plan[k].length = dims[k];
  for (std::size_t k = 0; k < axes.size(); ++k) {
    const auto rank = static_cast<std::int64_t>(dims.size());
    const std::int64_t axis = axes[k] < 0 ? axes[k] + rank : axes[k];
    if (axis < 0 || axis >= rank || steps[k] == 0) return node_refusal(node, "invalid axis or step");
    const std::int64_t dim = dims[static_cast<std::size_t>(axis)];
    const std::int64_t step = steps[k];
    std::int64_t start = (*starts)[k];
    std::int64_t end = (*ends)[k];
    if (start < 0) start += dim;
    if (end < 0) end += dim;
    if (step > 0) {
      start = std::clamp<std::int64_t>(start, 0, dim);
      end = std::clamp<std::int64_t>(end, 0, dim);
    } else {
      start = std::clamp<std::int64_t>(start, 0, dim - 1);
      end = std::clamp<std::int64_t>(end, -1, dim - 1);
    }
    const std::int64_t distance = step > 0 ? end - start : start - end;
    const std::int64_t stride = step > 0 ? step : -std::max(step, -std::numeric_limits<std::int64_t>::max());
    plan[static_cast<std::size_t>(axis)] = {
        .start = start, .step = step, .length = distance <= 0 ? 0 : ((distance - 1) / stride) + 1};
  }
  return plan;
}

std::expected<std::vector<std::int64_t>, Refusal> pad_begins(const lower::Graph& graph,
                                                             const lower::Node& node) {
  const std::size_t rank = input_tensor(graph, node, 0).dims.size();
  auto pads = const_ints(graph, node, 1);
  if (!pads) return std::unexpected(pads.error());
  std::vector<std::int64_t> axes(rank);
  std::iota(axes.begin(), axes.end(), std::int64_t{0});
  if (has_input(node, 3)) {
    auto given = const_ints(graph, node, 3);
    if (!given) return std::unexpected(given.error());
    axes = std::move(*given);
  }
  if (pads->size() != 2 * axes.size()) return node_refusal(node, "pads holds a start and an end per axis");
  std::vector<std::int64_t> begins(rank, 0);
  for (std::size_t k = 0; k < axes.size(); ++k) {
    const std::int64_t axis = axes[k] < 0 ? axes[k] + static_cast<std::int64_t>(rank) : axes[k];
    if (axis < 0 || axis >= static_cast<std::int64_t>(rank))
      return node_refusal(node, "axis outside the rank");
    begins[static_cast<std::size_t>(axis)] = (*pads)[k];
  }
  return begins;
}

std::expected<float, Refusal> pad_value(const lower::Graph& graph, const lower::Node& node) {
  if (!has_input(node, 2)) return 0.0F;
  auto value = const_floats(graph, node, 2);
  if (!value) return std::unexpected(value.error());
  if (value->size() != 1) return node_refusal(node, "scalar padding value expected");
  return value->front();
}

std::expected<std::vector<bool>, Refusal> reduced_axes(const lower::Graph& graph, const lower::Node& node) {
  auto attrs = attrs_of<lower::ReduceAttrs>(node);
  if (!attrs) return std::unexpected(attrs.error());
  const std::size_t rank = input_tensor(graph, node, 0).dims.size();
  std::vector<std::int64_t> axes;
  if (has_input(node, 1)) {
    auto given = const_ints(graph, node, 1);
    if (!given) return std::unexpected(given.error());
    axes = std::move(*given);
  }
  if (axes.empty() && (*attrs)->noop_with_empty_axes) return std::vector<bool>{};
  std::vector<bool> reduced(rank, axes.empty());
  for (const std::int64_t axis : axes) {
    const std::int64_t a = axis < 0 ? axis + static_cast<std::int64_t>(rank) : axis;
    if (a < 0 || a >= static_cast<std::int64_t>(rank)) return node_refusal(node, "axis outside the rank");
    reduced[static_cast<std::size_t>(a)] = true;
  }
  return reduced;
}

}  // namespace kirari::gpu::vk::net
