// NHWC layout with channels aligned to 16, and the chaining of the passes.
#include <algorithm>
#include <format>
#include <functional>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "lower/graph.h"
#include "lower/log.h"
#include "lower/passes.h"

namespace kirari::lower {
namespace {

// Internal float activation of rank 4, with at least kNhwcMinChannels channels: the only candidate for
// Nhwc16.
bool internal_image(const Graph& graph, TensorId id) {
  if (id == kNoTensor) return false;
  const Tensor& t = graph.tensors[id];
  return t.kind == TensorKind::Activation && t.known && t.dims.size() == 4 && t.type != DataType::I64 &&
         t.dims[1] >= kNhwcMinChannels && !is_graph_output(graph, id);
}

// Operations that read any image input in Nhwc16 whatever its shape.
bool layout_free(OpKind op) {
  switch (op) {
    case OpKind::Conv:
    case OpKind::ConvTranspose:
    case OpKind::Relu:
    case OpKind::LeakyRelu:
    case OpKind::Sigmoid:
    case OpKind::Tanh:
    case OpKind::Clip:
    case OpKind::Reciprocal:
    case OpKind::Erf:
    case OpKind::Cast:
    case OpKind::Identity:
    case OpKind::Concat:
    case OpKind::Split:
    case OpKind::Slice:
    case OpKind::Pad:
    case OpKind::Resize:
    case OpKind::DepthToSpace:
    case OpKind::SpaceToDepth:
    case OpKind::AveragePool:
    case OpKind::InstanceNormalization:
    case OpKind::QuantizeLinear:
    case OpKind::DequantizeLinear:
      return true;
    default:
      return false;
  }
}

// Can the node read or write this tensor in NHWC? Operations that reinterpret axes (Reshape, Transpose,
// Gather…) cannot.
bool accepts_nhwc(const Graph& graph, const Node& node, TensorId id) {
  if (layout_free(node.op)) return true;
  switch (node.op) {
    case OpKind::Add:
    case OpKind::Sub:
    case OpKind::Mul:
    case OpKind::Div:
    case OpKind::PRelu:  // a broadcast operand stays in Nchw
      return graph.tensors[id].dims == graph.tensors[node.outputs[0]].dims;
    case OpKind::GridSample:  // the [N, H, W, 2] grid has no channels; [N, 2, H, W] has two
      return id != node.inputs[1] || std::get<GridSampleAttrs>(node.attrs).grid_nchw;
    default:
      return false;
  }
}

// A node's internal image activations, coupled: a single layout for all of them. A convolution re-reads its
// input through its own kernel: it can change layout, only its output and its residual (read element by
// element) are coupled.
std::vector<TensorId> coupled(const Graph& graph, const Node& node) {
  std::vector<TensorId> candidates;
  if (node.op == OpKind::Conv) {
    candidates.push_back(node.outputs[0]);
    if (node.inputs.size() > kConvResidual) candidates.push_back(node.inputs[kConvResidual]);
  } else if (node.op == OpKind::GridSample) {
    // The grid is read by position, in its own layout: only the image and the output are coupled.
    candidates = {node.inputs[0], node.outputs[0]};
  } else if (node.op != OpKind::ConvTranspose) {
    candidates = node.inputs;
    candidates.insert(candidates.end(), node.outputs.begin(), node.outputs.end());
  }
  std::vector<TensorId> ids;
  for (const TensorId id : candidates) {
    if (internal_image(graph, id) && accepts_nhwc(graph, node, id)) ids.push_back(id);
  }
  return ids;
}

// Beyond this, the copy costs more than what the Conv gains from it. Since the copy in packets of eight
// channels (net_unary.comp, flat_copy 2), measured on DistilDRBA at 1080p (RTX 4070 Ti, bench
// [.drba_fused_bench]): block 2, 109 channels at 480 × 272, copy 0.128 ms for a head going from 0.416 to
// 0.084 ms; block 1, copy 0.022 ms for 0.168 → 0.065 ms (pass 2.68 → 2.41 ms). Before it, an
// element-by-element copy (0.39 ms at block 2) lost beyond 4 MiB.
constexpr std::uint64_t kNhwcCopyMaxBytes = std::uint64_t{64} << 20U;

// Channels from which the copy of a value that the network computes pays off on every card, as for its inputs
// without matrices (net/build.cpp).
constexpr std::int64_t kNhwcCopyMinChannels = 64;

// A graph input that only Convs read, and only as an image (kConvX), small enough for its Nhwc16 copy, which
// opens the fast variants to them, to pay off.
bool conv_only_input(const Graph& graph, std::span<const std::size_t> readers, TensorId id,
                     std::uint64_t max_bytes = kNhwcCopyMaxBytes) {
  const Tensor& t = graph.tensors[id];
  if (!t.known || t.dims.size() != 4 || t.type == DataType::I64 || t.dims[1] < kNhwcMinChannels ||
      is_graph_output(graph, id) || readers.empty() || storage_bytes(t) > max_bytes)
    return false;
  return std::ranges::all_of(readers, [&](std::size_t r) {
    const Node& node = graph.nodes[r];
    if (node.op != OpKind::Conv || node.inputs[kConvX] != id) return false;
    return std::ranges::count(node.inputs, id) == 1;
  });
}

// Nodes the fusions accept. Each fusion rereads the whole graph, so their time grows with the square of the
// node count: about a second at this bound. The largest graph the player runs, GMFSS's pair, has 1,900 here.
constexpr std::size_t kMaxFusedNodes = std::size_t{1} << 13U;

}  // namespace

int inputs_as_nhwc(Graph& graph, std::int64_t min_channels) {
  const std::vector<std::vector<std::size_t>> readers = consumers(graph);
  std::vector<std::pair<std::size_t, TensorId>> copies;
  for (const TensorId id : graph.inputs) {
    if (!conv_only_input(graph, readers[id], id) || graph.tensors[id].dims[1] < min_channels) continue;
    copies.emplace_back(*std::ranges::min_element(readers[id]), id);
  }
  // Each insertion shifts the following nodes: from the last first reader to the first.
  std::ranges::sort(copies, std::greater{});
  for (const auto& [first, id] : copies) {
    Tensor copy = graph.tensors[id];
    copy.name += "/nhwc16";
    copy.kind = TensorKind::Activation;
    const TensorId inner = add_tensor(graph, std::move(copy));
    replace_uses(graph, id, inner);
    // Just before the first reader: the copy does not live longer than needed.
    graph.nodes.insert(
        graph.nodes.begin() + static_cast<std::ptrdiff_t>(first),
        Node{.name = graph.tensors[inner].name, .op = OpKind::Identity, .inputs = {id}, .outputs = {inner}});
  }
  return static_cast<int>(copies.size());
}

int conv_inputs_as_nhwc(Graph& graph) {
  const std::vector<std::size_t> producer = producers(graph);
  const auto reads = [](const Node& node, TensorId id) {
    return node.op == OpKind::Conv && node.inputs[kConvX] == id;
  };
  std::vector<std::pair<std::size_t, TensorId>> copies;
  for (TensorId id = 0; id < graph.tensors.size(); ++id) {
    const Tensor& t = graph.tensors[id];
    if (producer[id] == kNoNode || t.layout != Layout::Nchw || !t.known || t.dims.size() != 4 ||
        t.type == DataType::I64 || t.dims[1] < kNhwcCopyMinChannels || storage_bytes(t) > kNhwcCopyMaxBytes)
      continue;
    const auto first = std::ranges::find_if(graph.nodes, [&](const Node& node) { return reads(node, id); });
    if (first != graph.nodes.end())
      copies.emplace_back(static_cast<std::size_t>(first - graph.nodes.begin()), id);
  }
  std::ranges::sort(copies, std::greater{});
  for (const auto& [first, id] : copies) {
    Tensor copy = graph.tensors[id];
    copy.name += "/nhwc16";
    copy.kind = TensorKind::Activation;
    copy.layout = Layout::Nhwc16;
    const TensorId inner = add_tensor(graph, std::move(copy));
    for (Node& node : graph.nodes)
      if (reads(node, id)) node.inputs[kConvX] = inner;
    graph.nodes.insert(
        graph.nodes.begin() + static_cast<std::ptrdiff_t>(first),
        Node{.name = graph.tensors[inner].name, .op = OpKind::Identity, .inputs = {id}, .outputs = {inner}});
  }
  return static_cast<int>(copies.size());
}

int inputs_as_nhwc_external(Graph& graph, std::int64_t min_channels) {
  const std::vector<std::vector<std::size_t>> readers = consumers(graph);
  int count = 0;
  for (const TensorId id : graph.inputs) {
    if (!conv_only_input(graph, readers[id], id, std::numeric_limits<std::uint64_t>::max()) ||
        graph.tensors[id].dims[1] < min_channels)
      continue;
    graph.tensors[id].layout = Layout::Nhwc16;
    ++count;
  }
  return count;
}

int outputs_as_nhwc_external(Graph& graph) {
  const std::vector<std::size_t> producer = producers(graph);
  int count = 0;
  for (const TensorId id : graph.outputs) {
    Tensor& t = graph.tensors[id];
    if (!t.known || t.dims.size() != 4 || t.type == DataType::I64 || t.dims[1] < kNhwcMinChannels ||
        producer[id] == kNoNode || is_graph_input(graph, id))
      continue;
    const Node& node = graph.nodes[producer[id]];
    const bool concat = node.op == OpKind::Concat && std::ranges::all_of(node.inputs, [&](TensorId in) {
                          return graph.tensors[in].layout == Layout::Nhwc16;
                        });
    if (node.op != OpKind::Conv && !concat) continue;
    t.layout = Layout::Nhwc16;
    ++count;
  }
  return count;
}

int assign_layout(Graph& graph) {
  std::vector<bool> nhwc(graph.tensors.size(), false);
  for (TensorId id = 0; id < graph.tensors.size(); ++id) nhwc[id] = internal_image(graph, id);
  // A tensor that one of its nodes cannot store in NHWC stays in Nchw.
  for (const Node& node : graph.nodes) {
    for (const auto* list : {&node.inputs, &node.outputs}) {
      for (const TensorId id : *list) {
        if (id != kNoTensor && !accepts_nhwc(graph, node, id)) nhwc[id] = false;
      }
    }
  }
  // Fixed point: if a coupled activation of a node stays in Nchw, all of them do.
  for (bool changed = true; changed;) {
    changed = false;
    for (const Node& node : graph.nodes) {
      const std::vector<TensorId> ids = coupled(graph, node);
      const bool any_nchw = std::ranges::any_of(ids, [&](TensorId id) { return !nhwc[id]; });
      for (const TensorId id : ids) {
        if (any_nchw && nhwc[id]) {
          nhwc[id] = false;
          changed = true;
        }
      }
    }
  }
  int count = 0;
  for (TensorId id = 0; id < graph.tensors.size(); ++id) {
    graph.tensors[id].layout = nhwc[id] ? Layout::Nhwc16 : Layout::Nchw;
    count += nhwc[id] ? 1 : 0;
  }
  return count;
}

std::expected<PassStats, Refusal> optimize(Graph& graph, const OptimizeOptions& options) {
  for (const Tensor& tensor : graph.tensors) {
    if (!tensor.known) {
      return std::unexpected(Refusal{RefusalCode::ShapeInvalid,
                                     std::format("{}: unknown shape, infer_shapes first", tensor.name)});
    }
  }
  PassStats stats;
  // First the nodes that nothing reads: folding them would spend its budget for nothing.
  stats.dead = eliminate_dead_code(graph);
  auto folded = fold_constants(graph);
  if (!folded) return std::unexpected(folded.error());
  stats.folded = *folded;
  stats.dead += eliminate_dead_code(graph);
  stats.identities = eliminate_identities(graph);
  if (graph.nodes.size() > kMaxFusedNodes) {
    return std::unexpected(Refusal{
        RefusalCode::FieldOutOfRange,
        std::format("{} nodes after constant folding, {} at most", graph.nodes.size(), kMaxFusedNodes)});
  }
  stats.gathers = gathers_as_slices(graph);
  stats.tiles = tiles_as_expands(graph);
  stats.ranks = squeeze_unit_batch(graph);
  if (stats.ranks > 0) stats.dead += eliminate_dead_code(graph);
  stats.pixel_shuffles = fuse_pixel_shuffles(graph);
  stats.grid_transposes = fold_grid_transposes(graph);
  if (options.transpose_conv_channels > 0)
    stats.transposes = transposes_as_convs(graph, options.transpose_conv_channels, options.transpose_phases,
                                           options.transpose_phases_min_pixels, options.transpose_whole);
  stats.space_pairs = cancel_space_pairs(graph);
  stats.bias = fuse_conv_bias(graph, options.float16);
  stats.leaky_relus = fuse_leaky_relus(graph);
  if (stats.leaky_relus > 0) stats.dead += eliminate_dead_code(graph);
  stats.residuals = fuse_residuals(graph);
  stats.activations = fuse_activations(graph);
  stats.gates = fuse_gates(graph);
  stats.spaces = fuse_spaces(graph);
  stats.joined = join_last_convs(graph, options.float16);
  stats.input_activations = fuse_input_activations(graph, options);
  stats.luma_chroma = fuse_luma_chroma(graph);
  stats.dead += eliminate_dead_code(graph);
  stats.constants = merge_constants(graph);
  if (options.input_nhwc && !options.input_nhwc_external)
    stats.input_copies = inputs_as_nhwc(graph, options.input_nhwc_min_channels);
  stats.nhwc = assign_layout(graph);
  if (options.input_nhwc_external)
    stats.nhwc += inputs_as_nhwc_external(graph, options.input_nhwc_min_channels);
  if (options.output_nhwc_external) stats.nhwc += outputs_as_nhwc_external(graph);
  if (options.input_nhwc) {
    const int copies = conv_inputs_as_nhwc(graph);
    stats.input_copies += copies;
    stats.nhwc += copies;
  }
  if (auto ok = validate(graph); !ok) return std::unexpected(ok.error());
  make_logger()->debug(
      "passes: {} folded, {} dead, {} no-op, {} rearrangements, {} biases, {} LeakyRelus of five nodes, {} "
      "residuals, {} activations, {} gates, {} DepthToSpace fused, {} last Convs joined, {} activations of "
      "inputs, {} luma and colour ends, {} grids folded, {} ConvTranspose as Conv, {} DepthToSpace and "
      "SpaceToDepth pairs "
      "cancelled, {} Gathers as Slices, {} rank-5 tensors brought down, {} Tiles as Expands, {} repeated "
      "constants, {} inputs copied to NHWC16, {} NHWC16 tensors; {} nodes left",
      stats.folded, stats.dead, stats.identities, stats.pixel_shuffles, stats.bias, stats.leaky_relus,
      stats.residuals, stats.activations, stats.gates, stats.spaces, stats.joined, stats.input_activations,
      stats.luma_chroma, stats.grid_transposes, stats.transposes, stats.space_pairs, stats.gathers,
      stats.ranks, stats.tiles, stats.constants, stats.input_copies, stats.nhwc, graph.nodes.size());
  return stats;
}

}  // namespace kirari::lower
