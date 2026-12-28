// Two convolutions with nothing between them but the DepthToSpace fused into the first one: together they are
// linear, one convolution of the image before it was enlarged. The end of GMFSS's GridNet, 64 channels to
// 256, shuffled to twice the size, then to three colours: one 5 × 5 to twelve channels makes eight times
// fewer products, and no tensor of 64 channels at twice the size is written then read.
//
// The last layer reads zeros beyond the enlarged image, where the joined weights would add what the first one
// makes of its own zeros: the outermost pixels have weights of their own (kConvRim).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "kernels/ref/half.h"
#include "lower/graph.h"
#include "lower/passes.h"

namespace kirari::lower {
namespace {

constexpr std::int64_t kKernel = 5;  // of the joined layer; 3 for each of the two
constexpr std::int64_t kTaps = kKernel * kKernel;

struct Layer {
  const ConvAttrs* attrs = nullptr;
  const Value* weights = nullptr;
  const Value* bias = nullptr;
};

// A 3 × 3 Conv that keeps the size of its image, its weights known, without a residual, a gate or a PRelu.
std::optional<Layer> layer_of(const Graph& graph, const Node& node) {
  const auto* attrs = std::get_if<ConvAttrs>(&node.attrs);
  if (node.op != OpKind::Conv || attrs == nullptr) return std::nullopt;
  const Layer layer{.attrs = attrs,
                    .weights = constant_operand(graph, node, kConvW),
                    .bias = constant_operand(graph, node, kConvB)};
  const auto absent = [&](std::size_t i) { return node.inputs.size() <= i || node.inputs[i] == kNoTensor; };
  if (layer.weights == nullptr || (layer.bias == nullptr && !absent(kConvB)) || !absent(kConvResidual) ||
      !absent(kConvSlope) || !absent(kConvRim))
    return std::nullopt;
  const Dims& w = layer.weights->dims;
  if (attrs->group != 1 || attrs->auto_pad != AutoPad::NotSet || attrs->strides != Pair{1, 1} ||
      attrs->dilations != Pair{1, 1} || attrs->pads != Quad{1, 1, 1, 1} || w.size() != 4 || w[2] != 3 ||
      w[3] != 3)
    return std::nullopt;
  return layer;
}

// Channel c of the pixel `cell` of a block of two by two, before the DepthToSpace that leaves `channels`.
std::int64_t before_space(BlockMode mode, std::int64_t channels, std::int64_t c, std::int64_t cell) {
  return mode == BlockMode::Dcr ? cell * channels + c : c * 4 + cell;
}

// What an output value is of the input's channels, at the 5 × 5 pixels around its own.
struct Joined {
  std::vector<double> weights;  // [channel][row][column]
  double bias = 0.0;
};

// Channel o of a pixel at these places of its row and of its column (rim_place).
Joined joined(const Layer& first, const Layer& last, std::int64_t o, std::int64_t row, std::int64_t column) {
  const std::int64_t inputs = first.weights->dims[1], middle = last.weights->dims[1];
  const auto beyond = [](std::int64_t place, std::int64_t tap) {
    return (place == kRimFirst && tap == 0) || (place == kRimLast && tap == 2);
  };
  Joined made{.weights = std::vector<double>(static_cast<std::size_t>(inputs * kTaps))};
  if (last.bias != nullptr) made.bias = last.bias->f[static_cast<std::size_t>(o)];
  for (std::int64_t tap = 0; tap < 9; ++tap) {
    if (beyond(row, tap / 3) || beyond(column, tap % 3)) continue;
    // The pixel of the enlarged image that this tap reads: a cell of a block, up to one block away.
    const std::int64_t v = row % 2 + tap / 3 + 1, u = column % 2 + tap % 3 + 1;
    const std::int64_t top = v / 2, left = u / 2, cell = v % 2 * 2 + u % 2;
    for (std::int64_t z = 0; z < middle; ++z) {
      const double weight = last.weights->f[static_cast<std::size_t>((o * middle + z) * 9 + tap)];
      const std::int64_t from = before_space(first.attrs->epilogue.space_mode, middle, z, cell);
      if (first.bias != nullptr) made.bias += weight * first.bias->f[static_cast<std::size_t>(from)];
      for (std::int64_t c = 0; c < inputs; ++c)
        for (std::int64_t t = 0; t < 9; ++t) {
          const std::int64_t to = (c * kKernel + top + t / 3) * kKernel + left + t % 3;
          made.weights[static_cast<std::size_t>(to)] +=
              weight * first.weights->f[static_cast<std::size_t>((from * inputs + c) * 9 + t)];
        }
    }
  }
  return made;
}

// Rounded once here when the graph stays in float16, as the GPU will hold them (fold_into_conv,
// pass_fuse.cpp). False: a value beyond the range.
bool settle(Value& value, bool round_half) {
  if (round_half && value.type == DataType::F16)
    for (float& v : value.f) v = kernels::ref::round_to_half(v);
  return std::ranges::all_of(value.f, [](float v) { return std::isfinite(v); });
}

// Conv n, enlarged by its DepthToSpace, then the Conv that alone reads it: n becomes both.
bool try_join(Graph& graph, std::size_t n, GraphIndex& index, bool round_half) {
  const std::optional<Layer> first = layer_of(graph, graph.nodes[n]);
  if (!first || first->attrs->epilogue.space != 2 || first->attrs->epilogue.act != Activation::None)
    return false;
  const TensorId between = graph.nodes[n].outputs[0];
  const auto reader = index.sole_reader(between);
  if (!reader) return false;
  const Node& next = graph.nodes[*reader];
  const std::optional<Layer> last = layer_of(graph, next);
  if (!last || next.inputs[kConvX] != between || last->attrs->epilogue.space != 0 ||
      last->attrs->in_slope != 1.0F)
    return false;
  const std::int64_t inputs = first->weights->dims[1], middle = last->weights->dims[1],
                     outputs = last->weights->dims[0];
  // The products of a pixel of the input; and an image, whose colours the kernel of the rim takes together.
  const std::int64_t before = (4 * middle * inputs + 4 * outputs * middle) * 9;
  if (outputs > 4 || 2 * 4 * outputs * inputs * kTaps > before) return false;

  const DataType type = first->weights->type;
  const std::int64_t line = inputs * kTaps + 1;
  Value weights = make_value(type, {4 * outputs, inputs, kKernel, kKernel});
  Value bias = make_value(type, {4 * outputs});
  Value rim = make_value(type, {kRimPlaces * kRimPlaces, outputs, line});
  const BlockMode mode = first->attrs->epilogue.space_mode;
  for (std::int64_t place = 0; place < kRimPlaces * kRimPlaces; ++place) {
    const std::int64_t row = place / kRimPlaces, column = place % kRimPlaces;
    for (std::int64_t o = 0; o < outputs; ++o) {
      const Joined made = joined(*first, *last, o, row, column);
      const auto copy = [&](Value& to, std::int64_t at) {
        std::ranges::transform(made.weights, to.f.begin() + at,
                               [](double w) { return static_cast<float>(w); });
      };
      copy(rim, (place * outputs + o) * line);
      rim.f[static_cast<std::size_t>((place * outputs + o + 1) * line - 1)] = static_cast<float>(made.bias);
      if (row >= 2 || column >= 2) continue;
      const std::int64_t channel = before_space(mode, outputs, o, row * 2 + column);
      copy(weights, channel * inputs * kTaps);
      bias.f[static_cast<std::size_t>(channel)] = static_cast<float>(made.bias);
    }
  }
  if (!settle(weights, round_half) || !settle(bias, round_half) || !settle(rim, round_half)) return false;

  ConvAttrs attrs = *last->attrs;
  attrs.kernel = {kKernel, kKernel};
  attrs.pads = {2, 2, 2, 2};
  attrs.in_slope = first->attrs->in_slope;
  attrs.epilogue.space = 2;
  attrs.epilogue.space_mode = mode;
  const TensorId out = next.outputs[0];
  const std::string name = next.name;
  graph.nodes.erase(graph.nodes.begin() + static_cast<std::ptrdiff_t>(*reader));
  Node& conv = graph.nodes[n];
  conv.name = name;
  conv.attrs = attrs;
  conv.outputs[0] = out;
  const TensorId x = conv.inputs[kConvX];
  const std::array constants{add_constant(graph, name + "/joined", std::move(weights)),
                             add_constant(graph, name + "/joined_bias", std::move(bias)),
                             add_constant(graph, name + "/rim", std::move(rim))};
  graph.nodes[n].inputs = {x, constants[0], constants[1], kNoTensor, kNoTensor, constants[2]};
  return true;
}

}  // namespace

int join_last_convs(Graph& graph, bool round_half) {
  int count = 0;
  GraphIndex index(graph);
  for (std::size_t n = 0; n < graph.nodes.size(); ++n) {
    if (!try_join(graph, n, index, round_half)) continue;
    index.invalidate();
    ++count;
  }
  return count;
}

}  // namespace kirari::lower
