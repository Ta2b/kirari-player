// The kernels of SPAN's blocks with their weights in registers; the contract is in conv_relay.h.
#include "gpu/vulkan/backend/net/conv_relay.h"

#include <algorithm>
#include <format>
#include <string>
#include <utility>
#include <variant>

#include "gpu/vulkan/backend/net/band.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/matrix_form.h"
#include "gpu/vulkan/backend/net/matrix_lanes.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

constexpr std::uint32_t kSubgroups = kRelayInvocations / kLanes;

// --- Layers ---

constexpr std::uint32_t kPlanes = 3;  // of an image
constexpr std::uint32_t kPixel = 4;   // values of it on each side of a pixel

// What both kernels ask of a Conv, apart from its window and the rest of its epilogue.
std::optional<RelayLayer> square_layer(const lower::Graph& graph, const lower::Node& node,
                                       const Target& target) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (!target.relay || node.op != lower::OpKind::Conv || attrs == nullptr || attrs->group != 1 ||
      attrs->epilogue.residual || attrs->in_slope != 1.0F ||
      constant_input(graph, node, lower::kConvW) == nullptr)
    return std::nullopt;
  const bool planes = attrs->epilogue.space == kPixel;
  if (attrs->epilogue.space > 1 && !planes) return std::nullopt;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  const auto suits = [](const lower::Tensor& t, lower::Layout layout) {
    return t.known && t.dims.size() == 4 && t.type == lower::DataType::F16 && t.layout == layout;
  };
  if (!suits(x, lower::Layout::Nhwc16) || x.dims[0] != 1 ||
      !suits(y, planes ? lower::Layout::Nchw : lower::Layout::Nhwc16) ||
      y.dims != (planes ? lower::Dims{1, kPlanes, kPixel * x.dims[2], kPixel * x.dims[3]} : x.dims))
    return std::nullopt;
  const RelayLayer layer{.channels = static_cast<std::uint32_t>(x.dims[1]),
                         .height = static_cast<std::uint32_t>(x.dims[2]),
                         .width = static_cast<std::uint32_t>(x.dims[3]),
                         .planes = planes};
  if (!std::ranges::contains(kRelayChannels, layer.channels)) return std::nullopt;
  return layer;
}

}  // namespace

bool centred_window(const lower::Graph& graph, const lower::Node& node, std::uint32_t side) {
  const auto win = conv_window(graph, node);
  return win && win->kh == side && win->kw == side && win->sh == 1 && win->sw == 1 && win->dh == 1 &&
         win->dw == 1 && win->pt == side / 2 && win->pl == side / 2;
}

std::optional<RelayLayer> relay_layer(const lower::Graph& graph, const lower::Node& node,
                                      const Target& target) {
  const auto layer = square_layer(graph, node, target);
  if (!layer) return std::nullopt;
  const lower::Epilogue& e = std::get<lower::ConvAttrs>(node.attrs).epilogue;
  if (e.gate || (e.act != lower::Activation::None && (e.act != lower::Activation::Relu || layer->planes)))
    return std::nullopt;
  return centred_window(graph, node, 3) ? layer : std::nullopt;
}

std::optional<RelayLayer> block_end_layer(const lower::Graph& graph, const lower::Node& node,
                                          const Target& target) {
  const auto layer = square_layer(graph, node, target);
  if (!layer) return std::nullopt;
  const lower::Epilogue& e = std::get<lower::ConvAttrs>(node.attrs).epilogue;
  if (layer->planes || !e.gate || e.act != lower::Activation::Tanh || !has_input(node, lower::kConvResidual))
    return std::nullopt;
  const lower::Tensor& r = graph.tensors[node.inputs[lower::kConvResidual]];
  if (r.dims != graph.tensors[node.outputs[0]].dims || r.type != lower::DataType::F16 ||
      r.layout != lower::Layout::Nhwc16)
    return std::nullopt;
  return centred_window(graph, node, 1) ? layer : std::nullopt;
}

void add_relay_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                          std::vector<KernelChoice>& out) {
  if (relay_layer(graph, node, target)) out.push_back({.variant = std::string(kRelay), .tuning = {}});
  if (block_end_layer(graph, node, target)) out.push_back({.variant = std::string(kBlockEnd), .tuning = {}});
}

// --- Weights ---

namespace {

// The six row points of three taps, F(4,3) at 0, ±3/4, ±3/2 and ∞.
std::array<double, 6> row_points(const std::array<double, 3>& taps) {
  constexpr double kA = 0.75;
  constexpr double kB = 1.5;
  constexpr double kA2 = kA * kA;
  constexpr double kB2 = kB * kB;
  const double at_a = 1.0 / (2.0 * kA2 * (kA2 - kB2));
  const double at_b = 1.0 / (2.0 * kB2 * (kB2 - kA2));
  return {taps[0] / (kA2 * kB2),
          at_a * (taps[0] + (kA * taps[1]) + (kA2 * taps[2])),
          at_a * (taps[0] - (kA * taps[1]) + (kA2 * taps[2])),
          at_b * (taps[0] + (kB * taps[1]) + (kB2 * taps[2])),
          at_b * (taps[0] - (kB * taps[1]) + (kB2 * taps[2])),
          taps[2]};
}

// The weight of an output and an input channel at the 24 points: [column point: 0, 1, −1, ∞][row point].
std::array<std::array<double, 6>, 4> at_points(const float* taps) {
  std::array<std::array<double, 3>, 4> columns{};
  for (std::size_t y = 0; y < 3; ++y) {
    const double left = taps[3 * y];
    const double middle = taps[(3 * y) + 1];
    const double right = taps[(3 * y) + 2];
    columns[0][y] = left;
    columns[1][y] = 0.5 * (left + middle + right);
    columns[2][y] = 0.5 * (left - middle + right);
    columns[3][y] = right;
  }
  std::array<std::array<double, 6>, 4> out{};
  for (std::size_t x = 0; x < 4; ++x) out[x] = row_points(columns[x]);
  return out;
}

// The channel of the Conv that an output of the kernel is: with planes, the kernel has the 4 × 4 values of a
// plane, row after row, before those of the next one.
std::uint32_t channel_of(std::uint32_t output, std::optional<lower::BlockMode> planes) {
  constexpr std::uint32_t kValues = kPixel * kPixel;
  if (planes != lower::BlockMode::Dcr) return output;
  return (output % kValues * kPlanes) + (output / kValues);
}

// The output channel that the products of the 3 × 3 have at row of the matrix o. A lane that turns a tile
// back to pixels takes four neighbouring channels: their sums come from a lane of two matrices, or at 48
// channels from two lanes of the last one.
std::uint32_t relay_channel(std::uint32_t channels, std::uint32_t o, std::uint32_t row) {
  const std::uint32_t lane = row % 8;
  const std::uint32_t second = row / 8;
  if (channels == 64) return (32 * (o % 2)) + (4 * lane) + (2 * (o / 2)) + second;
  return o < 2 ? (4 * lane) + (2 * o) + second : 32 + (4 * (lane % 4)) + (2 * (lane / 4)) + second;
}

}  // namespace

std::uint32_t block_end_channel(std::uint32_t channels, std::uint32_t o, std::uint32_t row) {
  const std::uint32_t lane = row % 8;
  const std::uint32_t second = row / 8;
  if (channels == 64) return (8 * lane) + (2 * o) + second;
  return o < 2 ? (4 * lane) + (2 * o) + second : 32 + (2 * lane) + second;
}

std::vector<std::byte> relay_weights(const lower::Tensor& w, std::optional<lower::BlockMode> planes) {
  const auto outputs = static_cast<std::uint32_t>(w.dims[0]);
  const auto inputs = static_cast<std::uint32_t>(w.dims[1]);
  const std::uint32_t tiles = outputs / kMatrixSide;
  const std::size_t pairs = std::size_t{outputs} * inputs;
  std::vector<std::array<std::array<double, 6>, 4>> points(pairs);
  for (std::size_t p = 0; p < pairs; ++p) points[p] = at_points(w.value.f.data() + (9 * p));

  // The points of a subgroup, in the order of net_conv_relay.comp: the column point ∞ and three row points,
  // or a row point and the column points 0, 1 and −1.
  std::vector<float> out;
  out.reserve(24 * pairs);
  for (std::uint32_t team = 0; team < kSubgroups; ++team) {
    for (std::uint32_t point = 0; point < 3; ++point) {
      const std::uint32_t row = team < 2 ? (3 * team) + point : team - 2;
      const std::uint32_t column = team < 2 ? 3 : point;
      for (std::uint32_t product = 0; product < inputs / kMatrixSide * tiles; ++product)
        add_lane_matrix(out, [&](const LaneWeight& at) {
          const std::uint32_t output = channel_of(relay_channel(outputs, product % tiles, at.output), planes);
          const std::uint32_t input = (product / tiles * kMatrixSide) + (4 * at.share) + at.four;
          return points[(std::size_t{output} * inputs) + input][column][row];
        });
    }
  }
  return half_floats(out);
}

std::vector<std::byte> relay_bias(const lower::Tensor* b, std::uint32_t outputs,
                                  std::optional<lower::BlockMode> planes) {
  std::vector<float> out(outputs, 0.0F);
  if (b != nullptr)
    for (std::uint32_t at = 0; at < outputs; ++at) out[at] = b->value.f[channel_of(at, planes)];
  return planes ? whole_floats(out) : half_floats(out);
}

std::vector<std::byte> block_end_weights(const lower::Tensor& w) {
  const auto channels = static_cast<std::uint32_t>(w.dims[0]);
  const std::uint32_t tiles = channels / kMatrixSide;
  std::vector<float> out;
  out.reserve(std::size_t{channels} * channels);
  for (std::uint32_t product = 0; product < tiles * tiles; ++product)
    add_lane_matrix(out, [&](const LaneWeight& at) {
      const std::uint32_t output = block_end_channel(channels, product % tiles, at.output);
      const std::uint32_t input = (4 * ((at.share * tiles) + (product / tiles))) + at.four;
      return w.value.f[(std::size_t{output} * channels) + input];
    });
  return half_floats(out);
}

std::vector<std::byte> block_end_bias(const lower::Tensor* b, std::uint32_t channels) {
  std::vector<float> out;
  for (std::uint32_t o = 0; o < channels / kMatrixSide; ++o)
    for (std::uint32_t lane = 0; lane < 8; ++lane)
      for (std::uint32_t second = 0; second < 2; ++second)
        out.push_back(b == nullptr ? 0.0F : b->value.f[block_end_channel(channels, o, lane + (8 * second))]);
  return half_floats(out);
}

}  // namespace detail

// --- Lowering ---

std::expected<void, Refusal> Lowerer::conv_relay(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  const auto layer = detail::relay_layer(graph_, n, target_);
  if (!layer)
    return detail::refuse_node(RefusalCode::FeatureUnavailable, n, "relay kernel unavailable for this node");
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const lower::Epilogue& e = std::get<lower::ConvAttrs>(n.attrs).epilogue;
  const lower::Tensor& weights = *constant_input(graph_, n, lower::kConvW);
  const auto planes = layer->planes ? std::optional(e.space_mode) : std::nullopt;
  const Binding w{.kind = BindingKind::Blob, .index = add_blob(detail::relay_weights(weights, planes))};
  const Binding b{.kind = BindingKind::Blob,
                  .index = add_blob(detail::relay_bias(constant_input(graph_, n, lower::kConvB),
                                                       static_cast<std::uint32_t>(weights.dims[0]), planes))};
  std::vector<Binding> bindings{x->binding, w, b, y->binding};
  const MatrixForm form = detail::lane_form(target_);
  if (form == MatrixForm::Emulated) {  // what a group shares, more than a CPU driver has
    bindings.push_back({.kind = BindingKind::Scratch});
    program_.scratch_bytes = std::max<std::uint64_t>(
        program_.scratch_bytes, std::uint64_t{target_.compute_units} * detail::kRelaySharedBytes);
  }
  // The planes are always stored whole, each four rows of theirs for one of the others.
  BandDispatch band{
      .push = {.to = layer->height,
               .output = layer->planes ? RowStore{.rows = layer->height} : detail::whole_rows(y->desc),
               .sources = {detail::whole_rows(x->desc)}},
      .sources = {{{.tensor = n.inputs[lower::kConvX], .binding = 0, .radius = 1}}},
      .output = {.tensor = n.outputs[0], .binding = 3},
      .height = layer->height,
      .row_bytes = layer->planes ? 0 : layer->width * layer->channels * 2};
  emit_band(index,
            matrix_shader(
                std::format("net_conv_relay_c{}{}", layer->channels, layer->planes ? "_planes" : ""), form),
            {layer->width, layer->height, target_.compute_units, e.act == lower::Activation::Relu ? 1U : 0U},
            std::move(bindings), band);
  return {};
}

std::expected<void, Refusal> Lowerer::conv_block_end(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  const auto layer = detail::block_end_layer(graph_, n, target_);
  if (!layer)
    return detail::refuse_node(RefusalCode::FeatureUnavailable, n, "block end unavailable for this node");
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto r = bind(n.inputs[lower::kConvResidual]);
  if (!r) return std::unexpected(r.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const Binding w{.kind = BindingKind::Blob,
                  .index = add_blob(detail::block_end_weights(*constant_input(graph_, n, lower::kConvW)))};
  const Binding b{
      .kind = BindingKind::Blob,
      .index = add_blob(detail::block_end_bias(constant_input(graph_, n, lower::kConvB), layer->channels))};
  BandDispatch band{.push = {.to = layer->height,
                             .output = detail::whole_rows(y->desc),
                             .sources = {detail::whole_rows(x->desc), detail::whole_rows(r->desc)}},
                    .sources = {{{.tensor = n.inputs[lower::kConvX], .binding = 0},
                                 {.tensor = n.inputs[lower::kConvResidual], .binding = 3, .in_place = true}}},
                    .output = {.tensor = n.outputs[0], .binding = 4},
                    .in_place_constant = 3,
                    .height = layer->height,
                    .row_bytes = layer->width * layer->channels * 2};
  emit_band(index,
            matrix_shader(std::format("net_conv_block_end_c{}", layer->channels), detail::lane_form(target_)),
            {layer->width, layer->height, target_.compute_units, 0U},
            {x->binding, w, b, r->binding, y->binding}, band);
  return {};
}

}  // namespace kirari::gpu::vk::net
