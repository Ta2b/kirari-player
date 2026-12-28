// The layers at both ends of SPAN's blocks; the contract is in conv_ends.h.
#include "gpu/vulkan/backend/net/conv_ends.h"

#include <algorithm>
#include <format>
#include <string>
#include <utility>
#include <variant>

#include "gpu/vulkan/backend/net/band.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/matrix_lanes.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

constexpr std::uint32_t kPlanes = 3;
constexpr std::uint32_t kCell = 2;  // values of the image on each side of a pixel
constexpr std::uint32_t kImageChannels = kPlanes * kCell * kCell;
constexpr std::uint32_t kTaps = 3;  // of the 3 × 3, on each side
constexpr std::uint32_t kImageSteps = 7;
constexpr std::uint32_t kAllRegisters = 64;  // of a lane, in matrices

// --- Layers ---

bool dims_are(const lower::Tensor& t, std::int64_t channels, std::int64_t height, std::int64_t width) {
  return t.known && t.type == lower::DataType::F16 && t.dims == lower::Dims{1, channels, height, width};
}

// A Conv alone, side × side, from float16 to C channels in Nhwc16.
std::optional<RelayLayer> linear_layer(const lower::Graph& graph, const lower::Node& node,
                                       std::uint32_t side) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (node.op != lower::OpKind::Conv || attrs == nullptr || attrs->group != 1 || attrs->in_slope != 1.0F ||
      attrs->epilogue.residual || attrs->epilogue.gate || attrs->epilogue.act != lower::Activation::None ||
      attrs->epilogue.space > 1 || constant_input(graph, node, lower::kConvW) == nullptr ||
      !centred_window(graph, node, side))
    return std::nullopt;
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (y.dims.size() != 4 || !dims_are(y, y.dims[1], y.dims[2], y.dims[3]) ||
      y.layout != lower::Layout::Nhwc16)
    return std::nullopt;
  const RelayLayer layer{.channels = static_cast<std::uint32_t>(y.dims[1]),
                         .height = static_cast<std::uint32_t>(y.dims[2]),
                         .width = static_cast<std::uint32_t>(y.dims[3])};
  if (!std::ranges::contains(kRelayChannels, layer.channels)) return std::nullopt;
  return layer;
}

// The 3 × 3 that opens the network, whoever reads the SpaceToDepth before it.
std::optional<EndsLayer> opening_layer(const lower::Graph& graph, lower::GraphIndex& nodes,
                                       std::size_t node) {
  if (node == lower::kNoNode) return std::nullopt;
  const auto size = linear_layer(graph, graph.nodes[node], kTaps);
  if (!size) return std::nullopt;
  const lower::TensorId x = graph.nodes[node].inputs[lower::kConvX];
  const std::size_t before = nodes.producer(x);
  if (before == lower::kNoNode || !dims_are(graph.tensors[x], kImageChannels, size->height, size->width))
    return std::nullopt;
  const lower::Node& space = graph.nodes[before];
  const auto* attrs = std::get_if<lower::BlockAttrs>(&space.attrs);
  if (space.op != lower::OpKind::SpaceToDepth || attrs == nullptr || attrs->blocksize != kCell)
    return std::nullopt;
  const lower::TensorId image = space.inputs[0];
  if (!lower::is_graph_input(graph, image) || graph.tensors[image].layout != lower::Layout::Nchw ||
      !dims_are(graph.tensors[image], kPlanes, std::int64_t{kCell} * size->height,
                std::int64_t{kCell} * size->width))
    return std::nullopt;
  return EndsLayer{.size = *size, .before = before, .opening = node, .image = image, .mode = attrs->mode};
}

// The 1 × 1 over the output of the opening and three others, joined.
std::optional<EndsLayer> closing_layer(const lower::Graph& graph, lower::GraphIndex& nodes,
                                       std::size_t node) {
  const auto size = linear_layer(graph, graph.nodes[node], 1);
  if (!size) return std::nullopt;
  const std::size_t before = nodes.producer(graph.nodes[node].inputs[lower::kConvX]);
  if (before == lower::kNoNode) return std::nullopt;
  const lower::Node& concat = graph.nodes[before];
  const auto* attrs = std::get_if<lower::AxisAttrs>(&concat.attrs);
  if (concat.op != lower::OpKind::Concat || attrs == nullptr || attrs->axis != 1 || concat.inputs.size() != 4)
    return std::nullopt;
  EndsLayer layer{.size = *size, .before = before};
  std::uint32_t others = 0;
  for (std::uint32_t k = 0; k < 4; ++k) {
    const lower::Tensor& t = graph.tensors[concat.inputs[k]];
    if (!dims_are(t, size->channels, size->height, size->width) || t.layout != lower::Layout::Nhwc16 ||
        t.kind != lower::TensorKind::Activation)
      return std::nullopt;
    const auto opening = layer.image == lower::kNoTensor
                             ? opening_layer(graph, nodes, nodes.producer(concat.inputs[k]))
                             : std::nullopt;
    if (opening) {
      layer.opening = opening->opening;
      layer.image = opening->image;
      layer.mode = opening->mode;
      layer.ranks[0] = k;
    } else if (others < 3) {
      layer.ranks[++others] = k;
    }
  }
  return layer.image == lower::kNoTensor ? std::nullopt : std::optional(layer);
}

}  // namespace

bool ends_by_columns(const Target& target) {
  return !target.relay && target.matrix_wino && target.matrix_columns_held;
}

std::optional<EndsLayer> ends_layer(const lower::Graph& graph, lower::GraphIndex& nodes, std::size_t node,
                                    const Target& target) {
  const lower::Node& n = graph.nodes[node];
  if ((!target.relay && !ends_by_columns(target)) || n.op != lower::OpKind::Conv ||
      nodes.sole_reader(n.inputs[lower::kConvX]) != node)
    return std::nullopt;
  const auto opening = opening_layer(graph, nodes, node);
  return opening ? opening : closing_layer(graph, nodes, node);
}

KernelChoice ends_choice(const EndsLayer& layer, std::size_t node) {
  return {.variant = std::string(layer.opening == node ? kFromImage : kJoined), .tuning = {}};
}

bool ends_kernel(const KernelChoice& choice) {
  return choice.variant == kFromImage || choice.variant == kJoined;
}

// --- Weights ---

namespace {

// A 3 × 3 of the image: weights [output][channel of the SpaceToDepth][row][column] and bias, in double.
struct ImageTaps {
  std::vector<double> taps;
  std::vector<double> bias;
};

ImageTaps opening_taps(const lower::Graph& graph, const EndsLayer& layer) {
  const lower::Node& n = graph.nodes[layer.opening];
  const lower::Tensor& w = *constant_input(graph, n, lower::kConvW);
  const lower::Tensor* b = constant_input(graph, n, lower::kConvB);
  ImageTaps out{.taps = {w.value.f.begin(), w.value.f.end()},
                .bias = std::vector<double>(layer.size.channels)};
  if (b != nullptr) std::ranges::copy(b->value.f, out.bias.begin());
  return out;
}

// What the opening gives to the outputs of the 1 × 1 that reads it: its weights and its bias through those of
// this one, to which the bias of the 1 × 1 is added.
ImageTaps through_closing(const ImageTaps& opening, const lower::Tensor& w, const lower::Tensor* b,
                          const EndsLayer& layer) {
  constexpr std::size_t kOf = std::size_t{kImageChannels} * kTaps * kTaps;  // of an output
  const std::size_t channels = layer.size.channels;
  ImageTaps out{.taps = std::vector<double>(channels * kOf), .bias = std::vector<double>(channels)};
  for (std::size_t o = 0; o < channels; ++o) {
    if (b != nullptr) out.bias[o] = b->value.f[o];
    for (std::size_t i = 0; i < channels; ++i) {
      const double weight = w.value.f[(((o * 4) + layer.ranks[0]) * channels) + i];
      out.bias[o] += weight * opening.bias[i];
      for (std::size_t t = 0; t < kOf; ++t) out.taps[(o * kOf) + t] += weight * opening.taps[(i * kOf) + t];
    }
  }
  return out;
}

// The weight of the image that a step of net_conv_ends.comp (ask_image) gives to an output: three lanes of a
// pixel have the columns of a row and a plane, the fourth one what the seven steps leave.
double image_weight(const ImageTaps& image, lower::BlockMode mode, std::uint32_t output, std::uint32_t step,
                    const LaneWeight& at) {
  const bool fourth = at.share == 3;
  if (fourth && step == kImageSteps - 1) return 0.0;
  const std::uint32_t row = fourth ? 2 : step / 3;
  const std::uint32_t plane = fourth ? 1 + (step / 3) : step % 3;
  const std::uint32_t column = fourth ? step % 3 : at.share;
  const std::uint32_t channel =
      mode == lower::BlockMode::Dcr ? (at.four * kPlanes) + plane : (plane * kCell * kCell) + at.four;
  return image.taps[(((((std::size_t{output} * kImageChannels) + channel) * kTaps) + row) * kTaps) + column];
}

// The output that the sums have at row of the matrix o of a part: a lane stores its channels side by side
// (net_conv_ends.comp, store).
std::uint32_t ends_channel(std::uint32_t channels, std::uint32_t parts, std::uint32_t part, std::uint32_t o,
                           std::uint32_t row) {
  const std::uint32_t lane = row % 8;
  const std::uint32_t second = row / 8;
  if (parts == 2) return (32 * part) + (4 * lane) + (2 * o) + second;
  return block_end_channel(channels, o, row);
}

// Both linear parts of a node: that of the image, then the weights of a 1 × 1 of the other tensors.
struct EndsParts {
  ImageTaps image;
  const lower::Tensor& w;
  bool joined;
};
EndsParts parts_of(const lower::Graph& graph, std::size_t node, const EndsLayer& layer) {
  const lower::Node& n = graph.nodes[node];
  const lower::Tensor& w = *constant_input(graph, n, lower::kConvW);
  const bool joined = layer.opening != node;
  ImageTaps image = opening_taps(graph, layer);
  if (joined) image = through_closing(image, w, constant_input(graph, n, lower::kConvB), layer);
  return {.image = std::move(image), .w = w, .joined = joined};
}

// The weight of the image that a step of net_conv_ends_columns.comp gives to an output: input 0 to 15 of the
// step.
double column_image_weight(const ImageTaps& image, lower::BlockMode mode, std::uint32_t output,
                           std::uint32_t step, std::uint32_t input) {
  const std::uint32_t read = (step * 4) + (input % 8 / 2);  // [plane][row][column]
  if (read >= kPlanes * kTaps * kTaps) return 0.0;
  const std::uint32_t cell = (input / 8 * kCell) + (input % 2);
  const std::uint32_t plane = read / (kTaps * kTaps);
  const std::uint32_t channel =
      mode == lower::BlockMode::Dcr ? (cell * kPlanes) + plane : (plane * kCell * kCell) + cell;
  return image
      .taps[(((std::size_t{output} * kImageChannels) + channel) * kTaps * kTaps) + (read % (kTaps * kTaps))];
}

}  // namespace

EndsWeights ends_columns_weights(const lower::Graph& graph, std::size_t node, const EndsLayer& layer) {
  const EndsParts parts = parts_of(graph, node, layer);
  const std::uint32_t channels = layer.size.channels;
  const std::uint32_t tiles = channels / kMatrixSide;
  const std::uint32_t steps = kImageSteps + (parts.joined ? 3 * tiles : 0);
  std::vector<float> weights;
  weights.reserve(std::size_t{channels} * steps * kMatrixSide);
  for (std::uint32_t o = 0; o < tiles; ++o)
    for (std::uint32_t step = 0; step < steps; ++step)
      for (std::uint32_t row = 0; row < kMatrixSide; ++row)
        for (std::uint32_t input = 0; input < kMatrixSide; ++input) {
          const std::uint32_t output = (o * kMatrixSide) + row;
          if (step < kImageSteps) {
            weights.push_back(
                static_cast<float>(column_image_weight(parts.image, layer.mode, output, step, input)));
            continue;
          }
          const std::uint32_t t = step - kImageSteps;
          const std::uint32_t from =
              (layer.ranks[1 + (t / tiles)] * channels) + (t % tiles * kMatrixSide) + input;
          weights.push_back(parts.w.value.f[(std::size_t{output} * 4 * channels) + from]);
        }
  std::vector<float> bias;
  bias.reserve(parts.image.bias.size());
  for (const double b : parts.image.bias) bias.push_back(static_cast<float>(b));
  return {.weights = half_floats(weights), .bias = whole_floats(bias)};
}

EndsWeights ends_weights(const lower::Graph& graph, std::size_t node, const EndsLayer& layer) {
  const EndsParts parts_taken = parts_of(graph, node, layer);
  const auto& [image, w, joined] = parts_taken;
  const std::uint32_t channels = layer.size.channels;
  const std::uint32_t tiles = channels / kMatrixSide;
  const std::uint32_t steps = kImageSteps + (joined ? 3 * tiles : 0);
  const std::uint32_t parts = steps * tiles >= kAllRegisters ? 2 : 1;
  const std::uint32_t own = tiles / parts;
  std::vector<float> weights;
  std::vector<float> bias;
  for (std::uint32_t part = 0; part < parts; ++part) {
    for (std::uint32_t step = 0; step < steps; ++step)
      for (std::uint32_t o = 0; o < own; ++o)
        add_lane_matrix(weights, [&](const LaneWeight& at) -> double {
          const std::uint32_t output = ends_channel(channels, parts, part, o, at.output);
          if (step < kImageSteps) return image_weight(image, layer.mode, output, step, at);
          const std::uint32_t t = step - kImageSteps;
          const std::uint32_t input =
              (layer.ranks[1 + (t / tiles)] * channels) + (4 * ((at.share * tiles) + (t % tiles))) + at.four;
          return w.value.f[(std::size_t{output} * 4 * channels) + input];
        });
    for (std::uint32_t o = 0; o < own; ++o)
      for (std::uint32_t row = 0; row < kMatrixSide; ++row)
        bias.push_back(static_cast<float>(
            image.bias[ends_channel(channels, parts, part, o, (row / 2) + (row % 2 * (kMatrixSide / 2)))]));
  }
  return {.weights = half_floats(weights), .bias = whole_floats(bias)};
}

}  // namespace detail

// --- Lowering ---

std::expected<void, Refusal> Lowerer::conv_ends(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  lower::GraphIndex nodes(graph_);
  const auto found = detail::ends_layer(graph_, nodes, index, target_);
  if (!found || found->before >= absorbed_.size() || !absorbed_[found->before])
    return detail::refuse_node(RefusalCode::InputMismatch, n, "kernel of two nodes, lowered for one");
  const detail::EndsLayer& layer = *found;
  const auto image = bind(layer.image);
  if (!image) return std::unexpected(image.error());
  const auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const bool by_columns = detail::ends_by_columns(target_);
  detail::EndsWeights blobs = by_columns ? detail::ends_columns_weights(graph_, index, layer)
                                         : detail::ends_weights(graph_, index, layer);
  std::vector<Binding> bindings{image->binding,
                                {.kind = BindingKind::Blob, .index = add_blob(std::move(blobs.weights))},
                                {.kind = BindingKind::Blob, .index = add_blob(std::move(blobs.bias))},
                                y->binding};
  BandDispatch band{.push = {.to = layer.size.height, .output = detail::whole_rows(y->desc)},
                    .output = {.tensor = n.outputs[0], .binding = 3},
                    .height = layer.size.height,
                    .row_bytes = layer.size.width * layer.size.channels * 2};
  const std::size_t sources = layer.opening == index ? 0 : kBandSources;
  for (std::size_t k = 0; k < sources; ++k) {
    const lower::TensorId id = graph_.nodes[layer.before].inputs[layer.ranks[k + 1]];
    const auto x = bind(id);
    if (!x) return std::unexpected(x.error());
    band.push.sources[k] = detail::whole_rows(x->desc);
    band.sources[k] = {.tensor = id, .binding = static_cast<std::uint32_t>(bindings.size())};
    bindings.push_back(x->binding);
  }
  if (by_columns) {
    // Several groups for each unit: none waits for another one.
    const std::uint32_t groups = 4 * std::max(target_.compute_units, 1U);
    emit_band(index, std::format("net_conv_ends_columns_c{}_s{}", layer.size.channels, sources),
              {layer.size.width, layer.size.height, groups}, std::move(bindings), band, groups);
    constexpr std::uint32_t kLanes = 32;
    if (target_.subgroup_size != kLanes) program_.dispatches.back().subgroup = kLanes;
    return {};
  }
  emit_band(index,
            matrix_shader(std::format("net_conv_ends_c{}_s{}", layer.size.channels, sources),
                          detail::lane_form(target_)),
            {layer.size.width, layer.size.height, target_.compute_units}, std::move(bindings), band);
  return {};
}

}  // namespace kirari::gpu::vk::net
