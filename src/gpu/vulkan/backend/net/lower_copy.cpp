// Lowering of the strided copies (Concat, Split, Slice, Transpose, Expand: net_copy.comp) and of the pixel
// rearrangements (DepthToSpace, SpaceToDepth, Pad). The rest is in net/lower.cpp.
#include <algorithm>
#include <array>
#include <cstring>
#include <format>
#include <limits>
#include <optional>
#include <span>
#include <variant>

#include "gpu/vulkan/backend/net/alias.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "lower/graph.h"
#include "lower/ops.h"

namespace kirari::gpu::vk::net {
namespace {
constexpr std::size_t kConcatInputs = 8;  // inputs of net_concat.comp
}  // namespace

using detail::copy_push;
using detail::CopyPush;
using detail::count_of;
using detail::dims_of;
using detail::put;
using detail::put_f;
using detail::refuse_node;

namespace {

// The only reader of the joined tensor, if the pattern is there: Concat of four phases on the channel axis,
// tensor neither output, nor stored elsewhere, nor host of another, read once by a DCR 2 × 2 DepthToSpace
// placed after it.
std::optional<std::size_t> phase_space_reader(const lower::Graph& graph,
                                              const std::vector<lower::Alias>& aliases, std::size_t index) {
  const lower::Node& n = graph.nodes[index];
  const auto* attrs = std::get_if<lower::AxisAttrs>(&n.attrs);
  if (attrs == nullptr || n.inputs.size() != 4 || n.outputs.size() != 1) return std::nullopt;
  const lower::TensorId joined = n.outputs[0];
  if (graph.tensors[joined].dims.size() != 4 || (attrs->axis != 1 && attrs->axis != -3) ||
      std::ranges::count(graph.outputs, joined) != 0)
    return std::nullopt;
  if (joined < aliases.size() && aliases[joined].parent != lower::kNoTensor) return std::nullopt;
  if (std::ranges::any_of(aliases, [&](const lower::Alias& a) { return a.parent == joined; }))
    return std::nullopt;
  std::size_t reader = lower::kNoNode;
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const auto uses = std::ranges::count(graph.nodes[k].inputs, joined);
    if (uses == 0) continue;
    if (reader != lower::kNoNode || uses != 1) return std::nullopt;
    reader = k;
  }
  if (reader == lower::kNoNode || reader <= index) return std::nullopt;
  const lower::Node& space = graph.nodes[reader];
  const auto* block = std::get_if<lower::BlockAttrs>(&space.attrs);
  if (space.op != lower::OpKind::DepthToSpace || block == nullptr || block->blocksize != 2 ||
      block->mode != lower::BlockMode::Dcr || space.inputs[0] != joined)
    return std::nullopt;
  return reader;
}

// The shared memory of net_phase_space.comp at most: 4 phases × 32 pixels × 64 channels in float (half up to
// 32 channels). Beyond Vulkan's minimum (16 KiB): a device that offers less keeps the Concat and the
// DepthToSpace.
constexpr std::uint32_t kPhaseSpaceShared = 4 * 32 * 64 * 4;

// Four phases of the same shape, output twice as large, at most 64 channels (net_phase_space.comp).
bool phase_space_shapes(std::span<const Desc4> phases, const Desc4& y) {
  const Desc4& x = phases.front();
  const auto same = [&](const Desc4& b) {
    return b.n == x.n && b.c == x.c && b.h == x.h && b.w == x.w && b.order == x.order && b.cp == x.cp;
  };
  return std::ranges::all_of(phases, same) && x.c <= 64 && y.n == x.n && y.c == x.c && y.h == 2 * x.h &&
         y.w == 2 * x.w;
}

}  // namespace

std::optional<std::expected<void, Refusal>> Lowerer::phase_space(std::size_t index) {
  if (target_.max_shared_memory < kPhaseSpaceShared) return std::nullopt;
  const std::optional<std::size_t> found = phase_space_reader(graph_, aliases_, index);
  if (!found) return std::nullopt;
  const std::size_t reader = *found;
  const lower::Node& n = graph_.nodes[index];
  const lower::TensorId joined = n.outputs[0];
  const lower::Tensor& whole = graph_.tensors[joined];
  const lower::Node& space = graph_.nodes[reader];
  // The output stored in place of the concatenated tensor (its life starts at this node, net/alias.h): it
  // must contain it.
  const lower::TensorId out = space.outputs[0];
  if (lower::storage_bytes(whole) > lower::storage_bytes(graph_.tensors[out])) return std::nullopt;
  std::vector<Bound> tensors;
  for (const lower::TensorId id : n.inputs) {
    auto x = bind(id);
    if (!x) return std::unexpected(x.error());
    tensors.push_back(*x);
  }
  auto y = bind(out);
  if (!y) return std::unexpected(y.error());
  const Desc4 x = tensors[0].desc;  // a copy: tensors grows below
  const std::array<Desc4, 4> phases{tensors[0].desc, tensors[1].desc, tensors[2].desc, tensors[3].desc};
  if (!phase_space_shapes(phases, y->desc)) return std::nullopt;
  // A grid beyond the device's limits: the copies, refused at the build and not by the driver.
  if (static_cast<std::uint64_t>(x.w + 31) / 32 > target_.max_workgroup_count_x ||
      static_cast<std::uint64_t>(x.h) * x.n > detail::kMaxGroups)
    return std::nullopt;
  std::vector<std::uint32_t> constants;
  std::vector<Binding> bindings;
  for (const Bound& b : tensors) {
    constants.push_back(b.type);
    bindings.push_back(b.binding);
  }
  constants.push_back(y->type);
  bindings.push_back(y->binding);
  // CH (5): 32 channels of shared memory are enough up to 32 channels. VEC (6): float16 phases in Nhwc16,
  // read eight channels at a time.
  constants.push_back(x.c <= 32 ? 32 : 64);
  const bool vec = x.order == 1 && x.cp % 8 == 0 &&
                   std::ranges::all_of(tensors, [](const Bound& b) { return b.type == 1; });
  constants.push_back(vec ? 1 : 0);
  // STORE8 (7): eight output pixels per 16-byte write; width a multiple of 8 (each row starts on a uvec4 of
  // the view), exact conversions (float16 phases).
  const bool store8 = y->type == 1 && y->desc.order == 0 && y->desc.w % 8 == 0 &&
                      std::ranges::all_of(tensors, [](const Bound& b) { return b.type == 1; });
  constants.push_back(store8 ? 1 : 0);
  tensors.push_back(*y);
  auto name = shader("net_phase_space", tensors);
  if (!name) return std::unexpected(name.error());
  std::vector<std::uint32_t> push;
  put(push, x);
  put(push, y->desc);
  emit(index, *name, std::move(constants), std::move(bindings), std::move(push),
       {(x.w + 31) / 32, x.h * x.n, 1});
  absorbed_.resize(graph_.nodes.size(), false);
  absorbed_[reader] = true;
  aliases_.resize(graph_.tensors.size());
  aliases_[joined] = {.parent = out};
  return std::expected<void, Refusal>{};
}

namespace {

// A tensor of rank 5 to 8 seen at rank 4 around axis: the axes before it merged into c, axis in h, the axes
// after it merged into w. The caller has bound the tensor: its elements fit in 32 bits.
Desc4 around_axis(const lower::Dims& dims, std::size_t axis) {
  const auto product = [&](std::size_t from, std::size_t to) {
    std::int64_t count = 1;
    for (std::size_t k = from; k < to; ++k) count *= dims[k];
    return static_cast<std::uint32_t>(count);
  };
  const std::uint32_t before = product(0, axis);
  return {.n = 1,
          .c = before,
          .h = product(axis, axis + 1),
          .w = product(axis + 1, dims.size()),
          .order = 0,
          .cp = before};
}

// The axis a Concat joins, counted from 0.
std::expected<std::size_t, Refusal> joined_axis(const lower::Node& n, std::size_t rank) {
  const auto* attrs = std::get_if<lower::AxisAttrs>(&n.attrs);
  if (attrs == nullptr) return refuse_node(RefusalCode::GraphInvalid, n, "attributes missing");
  const auto r = static_cast<std::int64_t>(rank);
  const std::int64_t axis = attrs->axis < 0 ? attrs->axis + r : attrs->axis;
  if (axis < 0 || axis >= r) return refuse_node(RefusalCode::ShapeInvalid, n, "axis outside the rank");
  return static_cast<std::size_t>(axis);
}

}  // namespace

std::expected<void, Refusal> Lowerer::concat_high_rank(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  auto y = bind(n.outputs[0], true);
  if (!y) return std::unexpected(y.error());
  const lower::Dims& out = y->tensor->dims;
  auto axis = joined_axis(n, out.size());
  if (!axis) return std::unexpected(axis.error());
  y->desc = around_axis(out, *axis);
  std::uint32_t start = 0;
  for (const lower::TensorId id : n.inputs) {
    auto x = bind(id, true);
    if (!x) return std::unexpected(x.error());
    x->desc = around_axis(x->tensor->dims, *axis);
    CopyPush c{.iter = dims_of(x->desc)};
    c.out_offset[2] = start;
    const auto bytes = slab_offset(*y->tensor, *axis, start);
    start += x->desc.h;
    if (bytes && aliased(aliases_, id, n.outputs[0], *bytes)) continue;  // written in place by its producer
    const std::array tensors{*x, *y};
    auto name = shader("net_copy", tensors);
    if (!name) return std::unexpected(name.error());
    emit_linear(index, *name, {x->type, y->type}, {x->binding, y->binding}, copy_push(x->desc, y->desc, c),
                count_of(x->desc));
  }
  return {};
}

std::expected<void, Refusal> Lowerer::concat(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  if (graph_.tensors[n.outputs[0]].dims.size() > 4) return concat_high_rank(index);
  if (auto fused = phase_space(index)) return *fused;
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const std::size_t rank = y->tensor->dims.size();
  const auto logical = joined_axis(n, rank);
  if (!logical) return std::unexpected(logical.error());
  const std::size_t axis = *logical + 4 - rank;  // in the rank-4 view
  struct Part {
    Bound x;
    CopyPush c;
    bool in_place = false;  // already written by its producer into its slice
  };
  std::vector<Part> parts;
  std::uint32_t offset = 0;
  std::int64_t start = 0;
  for (const lower::TensorId id : n.inputs) {
    auto x = bind(id);
    if (!x) return std::unexpected(x.error());
    CopyPush c{.iter = dims_of(x->desc)};
    c.out_offset[axis] = offset;
    offset += c.iter[axis];
    // Input already written in place by its producer.
    const auto bytes = slab_offset(*y->tensor, *logical, start);
    start += x->tensor->dims[*logical];
    // Or Nhwc16 input written in place by its Conv, in its channel slice.
    const bool in_place = (bytes && aliased(aliases_, id, n.outputs[0], *bytes)) ||
                          (axis == 1 && channel_slab_of(aliases_, id, n.outputs[0],
                                                        static_cast<std::uint64_t>(c.out_offset[1]) *
                                                            lower::element_size(x->tensor->type)));
    parts.push_back({.x = *x, .c = c, .in_place = in_place});
  }
  const auto copied = std::ranges::count(parts, false, &Part::in_place);
  // On the channels, two or more inputs to copy: one pass over the output per pack of 8 inputs
  // (net_concat.comp).
  if (axis == 1 && copied >= 2) {
    for (std::size_t from = 0; from < parts.size(); from += kConcatInputs) {
      const std::size_t count = std::min(kConcatInputs, parts.size() - from);
      if (std::ranges::all_of(parts.begin() + static_cast<std::ptrdiff_t>(from),
                              parts.begin() + static_cast<std::ptrdiff_t>(from + count),
                              [](const Part& p) { return p.in_place; }))
        continue;
      std::vector<Bound> tensors{*y};
      std::vector<std::uint32_t> constants{y->type, static_cast<std::uint32_t>(count)};
      std::vector<Binding> bindings;
      std::vector<std::uint32_t> views;
      std::uint32_t skip = 0;
      for (std::size_t k = 0; k < kConcatInputs; ++k) {
        if (k >= count) {
          constants.push_back(0);
          bindings.push_back(Binding{});
          continue;
        }
        const Part& part = parts[from + k];
        tensors.push_back(part.x);
        constants.push_back(part.x.type);
        bindings.push_back(part.x.binding);
        if (part.in_place) skip |= 1U << k;
        put(views, part.x.desc);
        views.push_back(part.c.out_offset[1]);
        views.push_back(part.c.iter[1]);
      }
      constants.push_back(skip);
      // One invocation per pixel when the output is float16 Nhwc16 with at most 64 stored channels (PIXELS).
      const bool pixels = y->type == 1 && y->desc.order == 1 && y->desc.cp <= 64;
      constants.push_back(pixels ? 1 : 0);
      bindings.push_back(y->binding);
      std::vector<std::byte> blob(views.size() * sizeof(std::uint32_t));
      std::memcpy(blob.data(), views.data(), blob.size());
      bindings.push_back({.kind = BindingKind::Blob, .index = add_blob(std::move(blob))});
      auto name = shader("net_concat", tensors);
      if (!name) return std::unexpected(name.error());
      std::vector<std::uint32_t> push;
      put(push, y->desc);
      emit_linear(index, *name, std::move(constants), std::move(bindings), std::move(push),
                  count_of(y->desc));
    }
    return {};
  }
  for (const Part& part : parts) {
    if (part.in_place) continue;
    const std::array tensors{part.x, *y};
    auto name = shader("net_copy", tensors);
    if (!name) return std::unexpected(name.error());
    emit_linear(index, *name, {part.x.type, y->type}, {part.x.binding, y->binding},
                copy_push(part.x.desc, y->desc, part.c), count_of(part.x.desc));
  }
  return {};
}

std::expected<void, Refusal> Lowerer::split(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  const auto* attrs = std::get_if<lower::SplitAttrs>(&n.attrs);
  if (attrs == nullptr) return refuse_node(RefusalCode::GraphInvalid, n, "attributes missing");
  auto axis = axis4(n, attrs->axis, x->tensor->dims.size());
  if (!axis) return std::unexpected(axis.error());
  std::int32_t offset = 0;
  for (const lower::TensorId id : n.outputs) {
    auto y = bind(id);
    if (!y) return std::unexpected(y.error());
    CopyPush c{.iter = dims_of(y->desc)};
    c.start[*axis] = offset;
    offset += static_cast<std::int32_t>(c.iter[*axis]);
    if (id < aliases_.size() && aliases_[id].parent == n.inputs[0]) continue;  // read in its source
    const std::array tensors{*x, *y};
    auto name = shader("net_copy", tensors);
    if (!name) return std::unexpected(name.error());
    emit_linear(index, *name, {x->type, y->type}, {x->binding, y->binding}, copy_push(x->desc, y->desc, c),
                count_of(y->desc));
  }
  return {};
}

std::expected<void, Refusal> Lowerer::slice(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  if (viewed(n)) return {};
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  auto plan = slice_plan(graph_, n);
  if (!plan) return std::unexpected(plan.error());
  const std::size_t skip = 4 - plan->size();
  CopyPush c{.iter = dims_of(y->desc)};
  for (std::size_t k = 0; k < plan->size(); ++k) {
    c.start[skip + k] = static_cast<std::int32_t>((*plan)[k].start);
    c.step[skip + k] = static_cast<std::int32_t>((*plan)[k].step);
  }
  const std::array tensors{*x, *y};
  auto name = shader("net_copy", tensors);
  if (!name) return std::unexpected(name.error());
  emit_linear(index, *name, {x->type, y->type}, {x->binding, y->binding}, copy_push(x->desc, y->desc, c),
              count_of(y->desc));
  return {};
}

// Expand: a copy whose broadcast axes keep the same input coordinate (zero stride).
std::expected<void, Refusal> Lowerer::expand(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const std::array<std::uint32_t, 4> from = dims_of(x->desc);
  CopyPush c{.iter = dims_of(y->desc)};
  for (std::size_t k = 0; k < 4; ++k) {
    if (from[k] == c.iter[k]) continue;
    if (from[k] != 1) return refuse_node(RefusalCode::ShapeInvalid, n, "broadcast outside the four axes");
    c.step[k] = 0;
  }
  const std::array tensors{*x, *y};
  auto name = shader("net_copy", tensors);
  if (!name) return std::unexpected(name.error());
  emit_linear(index, *name, {x->type, y->type}, {x->binding, y->binding}, copy_push(x->desc, y->desc, c),
              count_of(y->desc));
  return {};
}

std::expected<void, Refusal> Lowerer::transpose(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const std::size_t rank = x->tensor->dims.size();
  lower::Dims perm;
  if (const auto* attrs = std::get_if<lower::TransposeAttrs>(&n.attrs)) perm = attrs->perm;
  if (perm.empty()) {
    for (std::size_t k = rank; k-- > 0;) perm.push_back(static_cast<std::int64_t>(k));
  }
  if (perm.size() != rank) return refuse_node(RefusalCode::ShapeInvalid, n, "permutation of another rank");
  const std::size_t skip = 4 - rank;
  CopyPush c{.iter = dims_of(y->desc), .perm = 0};
  for (std::size_t k = 0; k < 4; ++k) {
    const auto axis = k < skip
                          ? static_cast<std::uint32_t>(k)
                          : static_cast<std::uint32_t>(perm[k - skip]) + static_cast<std::uint32_t>(skip);
    c.perm |= axis << (2 * k);
  }
  const std::array tensors{*x, *y};
  auto name = shader("net_copy", tensors);
  if (!name) return std::unexpected(name.error());
  emit_linear(index, *name, {x->type, y->type}, {x->binding, y->binding}, copy_push(x->desc, y->desc, c),
              count_of(y->desc));
  return {};
}

std::expected<void, Refusal> Lowerer::depth_space(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const auto* attrs = std::get_if<lower::BlockAttrs>(&n.attrs);
  if (attrs == nullptr || attrs->blocksize < 1)
    return refuse_node(RefusalCode::GraphInvalid, n, "blocksize missing");
  const std::uint32_t crd = attrs->mode == lower::BlockMode::Crd ? 1 : 0;
  const std::uint32_t mode = (n.op == lower::OpKind::SpaceToDepth ? 2U : 0U) + crd;
  const std::array tensors{*x, *y};
  auto name = shader("net_depth_space", tensors);
  if (!name) return std::unexpected(name.error());
  std::vector<std::uint32_t> push;
  put(push, x->desc);
  put(push, y->desc);
  push.push_back(static_cast<std::uint32_t>(attrs->blocksize));
  emit_linear(index, *name, {x->type, y->type, mode}, {x->binding, y->binding}, push, count_of(y->desc));
  return {};
}

std::expected<void, Refusal> Lowerer::pad(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  auto x = bind(n.inputs[0]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  auto begins = pad_begins(graph_, n);
  if (!begins) return std::unexpected(begins.error());
  auto fill = pad_value(graph_, n);
  if (!fill) return std::unexpected(fill.error());
  std::uint32_t mode = 0;
  if (const auto* attrs = std::get_if<lower::PadAttrs>(&n.attrs)) {
    mode = attrs->mode == lower::PadMode::Reflect ? 1U : (attrs->mode == lower::PadMode::Edge ? 2U : 0U);
  }
  const std::array tensors{*x, *y};
  auto name = shader("net_pad", tensors);
  if (!name) return std::unexpected(name.error());
  std::vector<std::uint32_t> push;
  put(push, x->desc);
  put(push, y->desc);
  std::array<std::int32_t, 4> begin4{};
  const std::size_t skip = 4 - begins->size();
  for (std::size_t k = 0; k < begins->size(); ++k) begin4[skip + k] = static_cast<std::int32_t>((*begins)[k]);
  for (const std::int32_t v : begin4) push.push_back(std::bit_cast<std::uint32_t>(v));
  put_f(push, *fill);
  emit_linear(index, *name, {x->type, y->type, mode}, {x->binding, y->binding}, push, count_of(y->desc));
  return {};
}

}  // namespace kirari::gpu::vk::net
