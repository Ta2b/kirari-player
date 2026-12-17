// Recognition of pixel rearrangements written as Reshape, Transpose, Reshape.
//
// PyTorch exports pixel_unshuffle this way (AnimeJaNai's SPAN "unshuffle"), and sometimes pixel_shuffle.
// Brought down to SpaceToDepth and DepthToSpace, they stay rank-4 operations that the NHWC layout can store.
#include <algorithm>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "lower/graph.h"
#include "lower/passes.h"

namespace kirari::lower {
namespace {

struct Rearrangement {
  OpKind op;
  BlockAttrs attrs;
};

// x: rank-4 input, t: rank-6 shape after the first Reshape, y: rank-4 output.
std::optional<Rearrangement> match(const Dims& x, const Dims& t, const Dims& perm, const Dims& y) {
  const std::int64_t n = x[0];
  const std::int64_t c = x[1];
  const std::int64_t h = x[2];
  const std::int64_t w = x[3];
  // SpaceToDepth : t = [N, C, H/b, b, W/b, b].
  const std::int64_t b = t[3];
  if (b > 1 && t[5] == b && h % b == 0 && w % b == 0 && t == Dims{n, c, h / b, b, w / b, b} &&
      y == Dims{n, c * b * b, h / b, w / b}) {
    if (perm == Dims{0, 1, 3, 5, 2, 4})
      return Rearrangement{OpKind::SpaceToDepth, {.blocksize = b, .mode = BlockMode::Crd}};
    if (perm == Dims{0, 3, 5, 1, 2, 4})
      return Rearrangement{OpKind::SpaceToDepth, {.blocksize = b, .mode = BlockMode::Dcr}};
  }
  // DepthToSpace CRD : t = [N, C/b², b, b, H, W] ; DCR : t = [N, b, b, C/b², H, W].
  for (const BlockMode mode : {BlockMode::Crd, BlockMode::Dcr}) {
    const std::int64_t s = mode == BlockMode::Crd ? t[2] : t[1];
    if (s < 2 || c % (s * s) != 0 || y != Dims{n, c / (s * s), h * s, w * s}) continue;
    const Dims crd{n, c / (s * s), s, s, h, w};
    const Dims dcr{n, s, s, c / (s * s), h, w};
    if (mode == BlockMode::Crd && t == crd && perm == Dims{0, 1, 4, 2, 5, 3}) {
      return Rearrangement{OpKind::DepthToSpace, {.blocksize = s, .mode = mode}};
    }
    if (mode == BlockMode::Dcr && t == dcr && perm == Dims{0, 3, 4, 1, 5, 2}) {
      return Rearrangement{OpKind::DepthToSpace, {.blocksize = s, .mode = mode}};
    }
  }
  return std::nullopt;
}

// The node that alone reads node's single output, if it is of type op.
std::optional<std::size_t> next_of(const Graph& graph, GraphIndex& index, const Node& node, OpKind op) {
  const TensorId out = node.outputs[0];
  if (is_graph_output(graph, out) || index.readers(out).size() != 1) return std::nullopt;
  const std::size_t next = index.readers(out)[0];
  if (graph.nodes[next].op != op || graph.nodes[next].inputs[0] != out) return std::nullopt;
  return next;
}

bool try_rearrangement(Graph& graph, std::size_t first, GraphIndex& index) {
  const Node& reshape = graph.nodes[first];
  if (reshape.op != OpKind::Reshape) return false;
  const auto second = next_of(graph, index, reshape, OpKind::Transpose);
  if (!second) return false;
  const auto third = next_of(graph, index, graph.nodes[*second], OpKind::Reshape);
  if (!third) return false;

  const Tensor& x = graph.tensors[reshape.inputs[0]];
  const Tensor& t = graph.tensors[reshape.outputs[0]];
  const Tensor& y = graph.tensors[graph.nodes[*third].outputs[0]];
  const auto* transpose = std::get_if<TransposeAttrs>(&graph.nodes[*second].attrs);
  if (transpose == nullptr || x.dims.size() != 4 || t.dims.size() != 6 || y.dims.size() != 4) return false;
  const auto found = match(x.dims, t.dims, transpose->perm, y.dims);
  if (!found) return false;

  // The new node takes the place of the last Reshape; the two others disappear.
  Node& last = graph.nodes[*third];
  last.op = found->op;
  last.attrs = found->attrs;
  last.inputs = {reshape.inputs[0]};
  graph.nodes.erase(graph.nodes.begin() + static_cast<std::ptrdiff_t>(*second));
  graph.nodes.erase(graph.nodes.begin() + static_cast<std::ptrdiff_t>(first));
  return true;
}

}  // namespace

int fold_grid_transposes(Graph& graph) {
  const std::vector<std::size_t> producer = producers(graph);
  const auto readers = consumers(graph);
  int folded = 0;
  for (Node& node : graph.nodes) {
    auto* attrs = std::get_if<GridSampleAttrs>(&node.attrs);
    if (node.op != OpKind::GridSample || attrs == nullptr || attrs->grid_nchw || node.inputs.size() < 2)
      continue;
    // Casts may separate the grid from its Transpose (float16 to float, convert_rife_fp16): element-wise,
    // they move before it, each read by the next one alone.
    std::vector<std::size_t> casts;
    TensorId grid = node.inputs[1];
    std::size_t from = producer[grid];
    while (from != kNoNode && graph.nodes[from].op == OpKind::Cast && readers[grid].size() == 1 &&
           !is_graph_output(graph, grid)) {
      casts.push_back(from);
      grid = graph.nodes[from].inputs[0];
      from = producer[grid];
    }
    if (from == kNoNode || graph.nodes[from].op != OpKind::Transpose) continue;
    if (!casts.empty() && (readers[grid].size() != 1 || is_graph_output(graph, grid))) continue;
    const Node& transpose = graph.nodes[from];
    const auto* perm = std::get_if<TransposeAttrs>(&transpose.attrs);
    const Tensor& source = graph.tensors[transpose.inputs[0]];
    if (perm == nullptr || perm->perm != Dims{0, 2, 3, 1} || source.dims.size() != 4 || source.dims[1] != 2)
      continue;
    const TensorId src = transpose.inputs[0];
    const Dims dims = source.dims;
    if (casts.empty()) {
      node.inputs[1] = src;
    } else {
      graph.nodes[casts.back()].inputs[0] = src;
      for (const std::size_t c : casts) graph.tensors[graph.nodes[c].outputs[0]].dims = dims;
    }
    attrs->grid_nchw = true;
    ++folded;
  }
  return folded;  // a Transpose without a reader leaves with the dead code
}

int fuse_pixel_shuffles(Graph& graph) {
  int fused = 0;
  GraphIndex index(graph);
  for (std::size_t n = 0; n < graph.nodes.size();) {
    if (try_rearrangement(graph, n, index)) {
      index.invalidate();
      ++fused;
    } else {
      ++n;
    }
  }
  return fused;
}

int cancel_space_pairs(Graph& graph) {
  int cancelled = 0;
  for (bool changed = true; changed;) {
    changed = false;
    const std::vector<std::size_t> producer = producers(graph);
    const auto readers = consumers(graph);
    for (std::size_t s = 0; s < graph.nodes.size() && !changed; ++s) {
      const Node& space = graph.nodes[s];
      const auto* to_depth = std::get_if<BlockAttrs>(&space.attrs);
      if (space.op != OpKind::SpaceToDepth || to_depth == nullptr) continue;
      const TensorId mid = space.inputs[0];
      const std::size_t d = producer[mid];
      if (d == kNoNode || readers[mid].size() != 1 || is_graph_output(graph, mid)) continue;
      const Node& depth = graph.nodes[d];
      const auto* to_space = std::get_if<BlockAttrs>(&depth.attrs);
      if (depth.op != OpKind::DepthToSpace || to_space == nullptr ||
          to_space->blocksize != to_depth->blocksize || to_space->mode != to_depth->mode)
        continue;
      // The DepthToSpace's input, read by it alone and written by a single-output node: that node now writes
      // the SpaceToDepth's output, of the same shape.
      const TensorId source = depth.inputs[0];
      const std::size_t maker = producer[source];
      if (maker == kNoNode || readers[source].size() != 1 || is_graph_output(graph, source) ||
          graph.nodes[maker].outputs.size() != 1 ||
          graph.tensors[source].dims != graph.tensors[space.outputs[0]].dims)
        continue;
      graph.nodes[maker].outputs[0] = space.outputs[0];
      graph.nodes.erase(graph.nodes.begin() + static_cast<std::ptrdiff_t>(std::max(s, d)));
      graph.nodes.erase(graph.nodes.begin() + static_cast<std::ptrdiff_t>(std::min(s, d)));
      ++cancelled;
      changed = true;
    }
  }
  return cancelled;  // orphan tensors leave with the dead code
}

}  // namespace kirari::lower
