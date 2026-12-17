// End of luma models wrapped in RGB (tools/upscale/wrap_luma_rgb.py: ArtCNN) fused into a LumaChroma node
// (passes.h, fuse_luma_chroma), the CUDA engine's recipe (gpu/nvidia/nets/artcnn/net.cu, end of the wrapper).
// The seven nodes of this end, four of them on the upscaled image, took 8.4 ms out of 24.3 for ArtCNN C4F16
// at 1080p to 4K on an RX 6500 (docs/engines.md): each re-reads and rewrites the whole image.
#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "lower/graph.h"
#include "lower/passes.h"

namespace kirari::lower {
namespace {

// Constant bounds of a Clip, ±infinity when one is missing; nullopt if one is computed.
std::optional<std::pair<float, float>> clip_bounds(const Graph& graph, const Node& clip) {
  std::pair bounds{-std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()};
  for (const std::size_t k : {std::size_t{1}, std::size_t{2}}) {
    if (clip.inputs.size() <= k || clip.inputs[k] == kNoTensor) continue;
    const Value* bound = constant_operand(graph, clip, k);
    if (bound == nullptr || bound->type == DataType::I64 || bound->f.size() != 1) return std::nullopt;
    (k == 1 ? bounds.first : bounds.second) = bound->f[0];
  }
  return bounds;
}

// The node op that writes id, when id has only its reader in the end (no other reader, not a graph output).
const Node* sole_from(const Graph& graph, GraphIndex& index, TensorId id, OpKind op) {
  if (id == kNoTensor || !index.sole_reader(id)) return nullptr;
  const std::size_t producer = index.producer(id);
  return producer != kNoNode && graph.nodes[producer].op == op ? &graph.nodes[producer] : nullptr;
}

// Concat along channels of three times the same rank-4 tensor: that tensor, otherwise kNoTensor.
TensorId tripled(const Node& concat) {
  const auto* attrs = std::get_if<AxisAttrs>(&concat.attrs);
  if (attrs == nullptr || (attrs->axis != 1 && attrs->axis != -3) || concat.inputs.size() != 3)
    return kNoTensor;
  const TensorId x = concat.inputs[0];
  return concat.inputs[1] == x && concat.inputs[2] == x ? x : kNoTensor;
}

// Y' = luma · R'G'B': a 1 × 1 Conv of rgb, from three channels to one, without bias or epilogue.
std::optional<std::array<float, 3>> luma_weights(const Graph& graph, std::size_t producer, TensorId rgb) {
  if (producer == kNoNode) return std::nullopt;
  const Node& conv = graph.nodes[producer];
  const auto* attrs = std::get_if<ConvAttrs>(&conv.attrs);
  if (conv.op != OpKind::Conv || attrs == nullptr || conv.inputs[kConvX] != rgb) return std::nullopt;
  if (conv.inputs.size() > kConvB && conv.inputs[kConvB] != kNoTensor) return std::nullopt;
  const Epilogue& e = attrs->epilogue;
  if (e.residual || e.act != Activation::None || e.gate || e.space > 1 || attrs->in_quant != 0.0F ||
      attrs->out_quant != 0.0F || attrs->group != 1 || attrs->strides != Pair{1, 1} || attrs->pads != Quad{})
    return std::nullopt;
  const Value* w = constant_operand(graph, conv, kConvW);
  if (w == nullptr || w->dims != Dims{1, 3, 1, 1} || w->f.size() != 3) return std::nullopt;
  return std::array{w->f[0], w->f[1], w->f[2]};
}

// Half-pixel linear Resize of H and W by exactly 2: scales [1, 1, 2, 2], or doubled sizes.
bool doubles(const Graph& graph, const Node& resize) {
  const auto* attrs = std::get_if<ResizeAttrs>(&resize.attrs);
  if (attrs == nullptr || attrs->mode != ResizeMode::Linear || attrs->coord != CoordMode::HalfPixel ||
      !attrs->axes.empty())
    return false;
  const Dims& x = graph.tensors[resize.inputs[0]].dims;
  const Dims& y = graph.tensors[resize.outputs[0]].dims;
  if (x.size() != 4 || y != Dims{x[0], x[1], 2 * x[2], 2 * x[3]}) return false;
  if (resize.inputs.size() <= 2 || resize.inputs[2] == kNoTensor) return true;  // sizes, hence scale 2
  const Value* scales = constant_operand(graph, resize, 2);
  return scales != nullptr && (scales->f.empty() || scales->f == std::vector<float>{1.0F, 1.0F, 2.0F, 2.0F});
}

// What the end reads and returns, once recognized.
struct Tail {
  TensorId rgb = kNoTensor;
  TensorId luma = kNoTensor;
  LumaChromaAttrs attrs;
};

// The upscaled color: ×2 Resize of R'G'B' − Concat(Y', Y', Y'), Y' derived from the same R'G'B'.
bool color_side(const Graph& graph, GraphIndex& index, const Node& resize, Tail& tail) {
  if (!doubles(graph, resize)) return false;
  const Node* sub = sole_from(graph, index, resize.inputs[0], OpKind::Sub);
  if (sub == nullptr || sub->inputs.size() != 2) return false;
  const Node* concat = sole_from(graph, index, sub->inputs[1], OpKind::Concat);
  if (concat == nullptr) return false;
  const TensorId y = tripled(*concat);
  if (y == kNoTensor) return false;
  const auto luma = luma_weights(graph, index.producer(y), sub->inputs[0]);
  if (!luma) return false;
  tail.rgb = sub->inputs[0];
  tail.attrs.luma = *luma;
  return true;
}

// The upscaled luma: Concat of itself three times, its Clip with constant bounds fused if it is its only
// reader.
bool luma_side(const Graph& graph, GraphIndex& index, const Node& concat, Tail& tail) {
  const TensorId up = tripled(concat);
  if (up == kNoTensor) return false;
  tail.luma = up;
  // The Concat reads the luma three times: sole_reader, which wants a single read, does not apply.
  const std::size_t producer = index.producer(up);
  const Node* clip = producer != kNoNode && graph.nodes[producer].op == OpKind::Clip &&
                             index.readers(up).size() == 1 && !is_graph_output(graph, up)
                         ? &graph.nodes[producer]
                         : nullptr;
  if (clip != nullptr) {
    if (const auto bounds = clip_bounds(graph, *clip)) {
      tail.luma = clip->inputs[0];
      tail.attrs.lo = bounds->first;
      tail.attrs.hi = bounds->second;
    }
  }
  return true;
}

// Clip(Add(upscaled color, upscaled luma)) at node m; the recognized end, or nullopt.
std::optional<Tail> match(const Graph& graph, std::size_t m, GraphIndex& index) {
  const Node& last = graph.nodes[m];
  if (last.op != OpKind::Clip || last.outputs.size() != 1) return std::nullopt;
  const auto bounds = clip_bounds(graph, last);
  if (!bounds) return std::nullopt;
  const Node* add = sole_from(graph, index, last.inputs[0], OpKind::Add);
  if (add == nullptr || add->inputs.size() != 2) return std::nullopt;
  for (const std::size_t k : {std::size_t{0}, std::size_t{1}}) {
    const Node* resize = sole_from(graph, index, add->inputs[k], OpKind::Resize);
    const Node* concat = sole_from(graph, index, add->inputs[1 - k], OpKind::Concat);
    Tail tail;
    tail.attrs.out_lo = bounds->first;
    tail.attrs.out_hi = bounds->second;
    if (resize == nullptr || concat == nullptr || !color_side(graph, index, *resize, tail) ||
        !luma_side(graph, index, *concat, tail))
      continue;
    const Tensor& rgb = graph.tensors[tail.rgb];
    const Tensor& out = graph.tensors[last.outputs[0]];
    const Dims& x = rgb.dims;
    if (x.size() != 4 || x[1] != 3 || out.dims != Dims{x[0], 3, 2 * x[2], 2 * x[3]} ||
        graph.tensors[tail.luma].dims != Dims{x[0], 1, 2 * x[2], 2 * x[3]} || out.type != rgb.type ||
        graph.tensors[tail.luma].type == DataType::I64)
      return std::nullopt;
    return tail;
  }
  return std::nullopt;
}

}  // namespace

int fuse_luma_chroma(Graph& graph) {
  int fused = 0;
  GraphIndex index(graph);
  for (std::size_t m = 0; m < graph.nodes.size(); ++m) {
    const std::optional<Tail> tail = match(graph, m, index);
    if (!tail) continue;
    // The final Clip becomes the whole end, in its place: rgb and the luma are written before it.
    Node& last = graph.nodes[m];
    last.op = OpKind::LumaChroma;
    last.attrs = tail->attrs;
    last.inputs = {tail->rgb, tail->luma};
    index.invalidate();
    ++fused;
  }
  return fused;
}

}  // namespace kirari::lower
