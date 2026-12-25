// The kernels with their weights in the registers of a unit; the contract is in conv_relay.h.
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
#include "kernels/ref/half.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

constexpr std::uint32_t kSubgroups = kRelayInvocations / kLanes;
constexpr int kPlanesSpace = 4;  // Epilogue::space of a layer that writes the planes of an image

// --- Layers ---

// An image that these kernels read or write.
bool relay_image(const lower::Tensor& t, lower::Layout layout = lower::Layout::Nhwc16) {
  return t.known && t.dims.size() == 4 && t.dims[0] == 1 && t.type == lower::DataType::F16 &&
         t.layout == layout;
}

// What both kernels ask of a Conv, apart from its channels, its window and its epilogue.
std::optional<RelayLayer> resident_layer(const lower::Graph& graph, const lower::Node& node,
                                         const Target& target) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (!target.relay || node.op != lower::OpKind::Conv || attrs == nullptr || attrs->group != 1 ||
      constant_input(graph, node, lower::kConvW) == nullptr)
    return std::nullopt;
  const lower::Epilogue& e = attrs->epilogue;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  const bool planes = e.space == kPlanesSpace;
  if (!relay_image(x) || !relay_image(y, planes ? lower::Layout::Nchw : lower::Layout::Nhwc16))
    return std::nullopt;
  const lower::Dims out = lower::conv_result_dims(y.dims, e);
  if (x.dims[2] != out[2] || x.dims[3] != out[3]) return std::nullopt;
  if (e.residual || e.gate) {
    if (!has_input(node, lower::kConvResidual)) return std::nullopt;
    const lower::Tensor& r = graph.tensors[node.inputs[lower::kConvResidual]];
    if (!relay_image(r) || r.dims != out) return std::nullopt;
  }
  return RelayLayer{.inputs = static_cast<std::uint32_t>(x.dims[1]),
                    .outputs = static_cast<std::uint32_t>(out[1]),
                    .height = static_cast<std::uint32_t>(x.dims[2]),
                    .width = static_cast<std::uint32_t>(x.dims[3]),
                    .space = e.space > 1 ? static_cast<std::uint32_t>(e.space) : 1,
                    .channel_first = e.space_mode == lower::BlockMode::Crd,
                    .planes = planes};
}

// A slope that the shader applies as x + k |x| (leaky).
bool relay_slope(float slope) {
  return slope >= 0.0F && slope < 1.0F;
}

// The first slice of a layer: the whole of it with 48 outputs, otherwise 64 channels on each side; nothing if
// the kernel has no such one.
std::optional<RelaySlice> first_slice(const RelayLayer& layer) {
  if (layer.outputs == 48 &&
      (layer.planes ? std::ranges::contains(kRelayChannels, layer.inputs) : layer.inputs == 48))
    return RelaySlice{.inputs = layer.inputs, .outputs = layer.outputs};
  const std::uint32_t of_pixel = layer.outputs / (layer.space * layer.space);
  if (layer.planes || layer.inputs % 64 != 0 || of_pixel % 64 != 0) return std::nullopt;
  return RelaySlice{.inputs = 64, .outputs = 64};
}
// The output of the Conv at this rank of the slices: those of a pixel come together, those of a plane do with
// planes.
std::uint32_t output_at(const RelayLayer& layer, std::uint32_t rank) {
  const std::uint32_t pixels = layer.space * layer.space;
  const std::uint32_t together = layer.planes ? pixels : layer.outputs / pixels;
  if (layer.channel_first == layer.planes) return rank;
  return (rank % together * (layer.outputs / together)) + (rank / together);
}

// The window of a layer, set in it: so many taps at least, with stride and dilation 1, in the 3 × 3 around
// the pixel.
bool around_pixel(const lower::Graph& graph, const lower::Node& node, std::uint32_t taps, RelayLayer& layer) {
  const auto win = conv_window(graph, node);
  if (!win || win->sh != 1 || win->sw != 1 || win->dh != 1 || win->dw != 1 || win->kh * win->kw < taps)
    return false;
  const auto inside = [](std::uint32_t side, std::uint32_t before) {
    return before <= 1 && side <= 2 + before;
  };
  if (!inside(win->kh, win->pt) || !inside(win->kw, win->pl)) return false;
  layer.top = 1 - win->pt;
  layer.left = 1 - win->pl;
  return true;
}

}  // namespace

bool centred_window(const lower::Graph& graph, const lower::Node& node, std::uint32_t side) {
  const auto win = conv_window(graph, node);
  return win && win->kh == side && win->kw == side && win->sh == 1 && win->sw == 1 && win->dh == 1 &&
         win->dw == 1 && win->pt == side / 2 && win->pl == side / 2;
}

std::optional<RelayLayer> relay_layer(const lower::Graph& graph, const lower::Node& node,
                                      const Target& target) {
  auto layer = resident_layer(graph, node, target);
  if (!layer || !first_slice(*layer)) return std::nullopt;
  const auto& attrs = std::get<lower::ConvAttrs>(node.attrs);
  const lower::Epilogue& e = attrs.epilogue;
  const bool ends = e.act == lower::Activation::None || e.act == lower::Activation::Relu ||
                    (e.act == lower::Activation::LeakyRelu && relay_slope(e.alpha));
  if (e.gate || !ends || (attrs.in_slope != 1.0F && !relay_slope(attrs.in_slope))) return std::nullopt;
  if (layer->planes ? e.residual || e.act != lower::Activation::None
                    : layer->space > 2 || (layer->space == 2 && e.residual))
    return std::nullopt;
  // Fewer taps than a phase of a ConvTranspose has take fewer products directly than by the Winograd.
  return around_pixel(graph, node, 4, *layer) ? layer : std::nullopt;
}

std::optional<RelayLayer> block_end_layer(const lower::Graph& graph, const lower::Node& node,
                                          const Target& target) {
  const auto layer = resident_layer(graph, node, target);
  if (!layer || layer->inputs != layer->outputs || !std::ranges::contains(kRelayChannels, layer->inputs) ||
      layer->space != 1)
    return std::nullopt;
  const auto& attrs = std::get<lower::ConvAttrs>(node.attrs);
  const lower::Epilogue& e = attrs.epilogue;
  if (!e.gate || e.residual || e.act != lower::Activation::Tanh || attrs.in_slope != 1.0F)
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
std::array<std::array<double, 6>, 4> at_points(const std::array<float, 9>& taps) {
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

std::vector<std::byte> relay_weights(const lower::Tensor& w, const RelayLayer& layer, const RelaySlice& slice,
                                     double factor) {
  const std::uint32_t tiles = slice.outputs / kMatrixSide;
  const std::size_t pairs = std::size_t{slice.outputs} * slice.inputs;
  const auto rows = static_cast<std::size_t>(w.dims[2]);
  const auto columns = static_cast<std::size_t>(w.dims[3]);
  const auto taps_of = [&](std::uint32_t rank, std::size_t input) {
    std::array<float, 9> taps{};
    const std::size_t output = output_at(layer, rank);
    const float* from = w.value.f.data() + (((output * layer.inputs) + input) * rows * columns);
    for (std::size_t y = 0; y < rows; ++y)
      for (std::size_t x = 0; x < columns; ++x)
        taps[(3 * (layer.top + y)) + layer.left + x] = from[(y * columns) + x];
    return taps;
  };
  std::vector<std::array<std::array<double, 6>, 4>> points(pairs);
  for (std::size_t p = 0; p < pairs; ++p)
    points[p] = at_points(taps_of(slice.output + static_cast<std::uint32_t>(p / slice.inputs),
                                  slice.input + (p % slice.inputs)));

  // The points of a subgroup, in the order of net_conv_relay.comp: the column point ∞ and three row points,
  // or a row point and the column points 0, 1 and −1.
  std::vector<float> out;
  out.reserve(24 * pairs);
  for (std::uint32_t team = 0; team < kSubgroups; ++team) {
    for (std::uint32_t point = 0; point < 3; ++point) {
      const std::uint32_t row = team < 2 ? (3 * team) + point : team - 2;
      const std::uint32_t column = team < 2 ? 3 : point;
      for (std::uint32_t product = 0; product < slice.inputs / kMatrixSide * tiles; ++product)
        add_lane_matrix(out, [&](const LaneWeight& at) {
          const std::uint32_t output = relay_channel(slice.outputs, product % tiles, at.output);
          const std::uint32_t input = (product / tiles * kMatrixSide) + (4 * at.share) + at.four;
          return factor * points[(std::size_t{output} * slice.inputs) + input][column][row];
        });
    }
  }
  return half_floats(out);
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

namespace {

// A LeakyRelu of the relay: (1 + a) / 2 times x + k |x|, k = (1 − a) / (1 + a), for a slope a.
struct RelaySlope {
  bool applied = false;
  double factor = 1.0;
  double k = 0.0;
};
RelaySlope relay_slope_of(double a) {
  return {.applied = true, .factor = (1.0 + a) / 2.0, .k = (1.0 - a) / (1.0 + a)};
}

// A float16 twice in a word of the push constants: an operand for two values.
std::uint32_t twice(double v) {
  const std::uint32_t half = kernels::ref::float_to_half(static_cast<float>(v));
  return half | (half << 16U);
}

// Constants 0 and 1 of net_conv_relay.comp.
constexpr std::uint32_t kRelayRelu = 1;
constexpr std::uint32_t kRelayLeakyIn = 2;
constexpr std::uint32_t kRelayLeakyOut = 4;
enum class RelayMore : std::uint32_t { Nothing, Place, Residual };

}  // namespace

std::expected<void, Refusal> Lowerer::conv_relay(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  const auto layer = detail::relay_layer(graph_, n, target_);
  if (!layer)
    return detail::refuse_node(RefusalCode::FeatureUnavailable, n, "relay kernel unavailable for this node");
  const auto& attrs = std::get<lower::ConvAttrs>(n.attrs);
  const lower::Epilogue& e = attrs.epilogue;
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  std::optional<Bound> residual;
  if (e.residual) {
    auto r = bind(n.inputs[lower::kConvResidual]);
    if (!r) return std::unexpected(r.error());
    residual = *r;
  }

  detail::RelaySlice slice = *detail::first_slice(*layer);
  const std::uint32_t across = layer->inputs / slice.inputs;
  const std::uint32_t slices = layer->outputs / slice.outputs;
  const RelaySlope in = attrs.in_slope == 1.0F ? RelaySlope{} : relay_slope_of(attrs.in_slope);
  // The kernel takes the Relu before what it adds: with something to add, a LeakyRelu of slope 0, after it.
  const bool relu = e.act == lower::Activation::Relu;
  const bool relu_first = relu && across == 1 && !residual;
  const RelaySlope out = e.act == lower::Activation::LeakyRelu ? relay_slope_of(e.alpha)
                         : relu && !relu_first                 ? relay_slope_of(0.0)
                                                               : RelaySlope{};

  const lower::Tensor& w = *constant_input(graph_, n, lower::kConvW);
  const lower::Tensor* bias = constant_input(graph_, n, lower::kConvB);
  const MatrixForm form = detail::lane_form(target_);
  const std::uint32_t groups = std::max(target_.compute_units, slices);
  if (form == MatrixForm::Emulated)  // what a group shares, more than a CPU driver has
    program_.scratch_bytes =
        std::max<std::uint64_t>(program_.scratch_bytes, std::uint64_t{groups} * detail::kRelaySharedBytes);
  // A row and a column of the dispatch are two of the outputs with a DepthToSpace; with planes, the kernel
  // knows its places by itself.
  RowStore rows = detail::whole_rows(y->desc);
  if (layer->planes) rows = {};
  rows.rows = layer->height;
  rows.row *= layer->space;
  rows.pixel *= layer->space;

  for (std::uint32_t i = 0; i < across; ++i) {
    const bool last = i + 1 == across;
    const RelayMore more = i > 0 ? RelayMore::Place : residual ? RelayMore::Residual : RelayMore::Nothing;
    const std::uint32_t activation = (last && relu_first ? kRelayRelu : 0) |
                                     (in.applied ? kRelayLeakyIn : 0) |
                                     (last && out.applied ? kRelayLeakyOut : 0);
    std::vector<std::byte> held;
    for (std::uint32_t o = 0; o < slices; ++o) {
      slice.input = i * slice.inputs;
      slice.output = o * slice.outputs;
      const auto part = detail::relay_weights(w, *layer, slice, in.factor * out.factor);
      held.insert(held.end(), part.begin(), part.end());
    }
    std::vector<float> added(layer->outputs, 0.0F);
    if (i == 0 && bias != nullptr)
      for (std::uint32_t o = 0; o < layer->outputs; ++o)
        added[o] = static_cast<float>(out.factor * bias->value.f[detail::output_at(*layer, o)]);
    const Binding weights{.kind = BindingKind::Blob, .index = add_blob(std::move(held))};
    const Binding biases{.kind = BindingKind::Blob,
                         .index = add_blob(layer->planes ? whole_floats(added) : half_floats(added))};
    // Only a launch that adds the residual reads its place: any buffer for the others.
    std::vector<Binding> bindings{x->binding, weights, biases, y->binding,
                                  more == RelayMore::Residual ? residual->binding : weights};
    if (form == MatrixForm::Emulated) bindings.push_back({.kind = BindingKind::Scratch});
    BandDispatch band{.push = {.to = layer->height,
                               .width = layer->width,
                               .height = layer->height,
                               .in_slope = twice(in.k),
                               .out_slope = twice(out.k),
                               .scale = twice(out.factor),
                               .slices = slices,
                               .side_by_side = slices / (layer->space * layer->space),
                               .output = rows,
                               .sources = {detail::whole_rows(x->desc, i * slice.inputs)}},
                      .sources = {{{.tensor = n.inputs[lower::kConvX], .binding = 0, .radius = 1}}},
                      .output = {.tensor = n.outputs[0], .binding = 3},
                      .in_place_constant = 1,
                      .height = layer->height,
                      .row_bytes = layer->space > 1 ? 0 : layer->width * layer->outputs * 2,
                      .tiles = detail::div_up(layer->width, 16) * slices,
                      .cycles = tile_cycles(3 * slice.inputs * slice.outputs)};
    if (more == RelayMore::Residual) {
      // In its place, the outputs add it as it is.
      band.push.sources[1] = detail::whole_rows(residual->desc);
      band.sources[1] = {.tensor = n.inputs[lower::kConvResidual], .binding = 4, .in_place = !out.applied};
    }
    Dispatch dispatch{
        .node = static_cast<std::uint32_t>(index),
        .shader = matrix_shader(
            std::format("net_conv_relay_c{}{}", slice.inputs, layer->planes ? "_planes" : ""), form),
        .constants = {activation, std::to_underlying(more)},
        .bindings = std::move(bindings),
        .push = band.push.words(),
        .groups = {groups, 1, 1}};
    emit_band(std::move(dispatch), band);
  }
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
      .index = add_blob(detail::block_end_bias(constant_input(graph_, n, lower::kConvB), layer->inputs))};
  BandDispatch band{.push = {.to = layer->height,
                             .width = layer->width,
                             .height = layer->height,
                             .output = detail::whole_rows(y->desc),
                             .sources = {detail::whole_rows(x->desc), detail::whole_rows(r->desc)}},
                    .sources = {{{.tensor = n.inputs[lower::kConvX], .binding = 0},
                                 {.tensor = n.inputs[lower::kConvResidual], .binding = 3, .in_place = true}}},
                    .output = {.tensor = n.outputs[0], .binding = 4},
                    .in_place_constant = 3,
                    .height = layer->height,
                    .row_bytes = layer->width * layer->outputs * 2,
                    .tiles = detail::div_up(layer->width, 16),
                    .cycles = tile_cycles(layer->inputs * layer->outputs)};
  emit_band({.node = static_cast<std::uint32_t>(index),
             .shader = matrix_shader(std::format("net_conv_block_end_c{}", layer->outputs),
                                     detail::lane_form(target_)),
             .constants = {layer->width, layer->height, target_.compute_units, 0U},
             .bindings = {x->binding, w, b, r->binding, y->binding},
             .groups = {target_.compute_units, 1, 1}},
            band);
  return {};
}

}  // namespace kirari::gpu::vk::net
