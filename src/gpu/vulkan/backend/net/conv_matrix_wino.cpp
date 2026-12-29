// The matrix_wino variants of a float16 Conv; the contract is in conv_matrix_wino.h.
#include "gpu/vulkan/backend/net/conv_matrix_wino.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <iterator>
#include <span>
#include <string>
#include <utility>

#include "gpu/vulkan/backend/net/conv_gate.h"
#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

constexpr std::uint32_t kLanes = 32;       // of a subgroup
constexpr std::uint32_t kSide = 16;        // of a matrix: tiles, input or output channels
constexpr std::uint32_t kStagePoints = 2;  // row points of a stage
constexpr std::uint32_t kGateRows = 2;     // GATE_ROWS of the shader

}  // namespace

// --- Shape ---

std::uint32_t MatrixWinoShape::invocations() const {
  return div_up(cout, kSide) * kLanes;
}

std::uint32_t MatrixWinoShape::shared_bytes(bool gate) const {
  constexpr std::uint32_t kMatrixHalves = kSide * kSide * 2;  // bytes of a float16 matrix
  const std::uint32_t row_points = splits(gate) ? 1 : kStagePoints;
  const std::uint32_t inputs =
      batch * div_up(cin, kSide) / parts(gate) * row_points * (columns + 2) * kMatrixHalves;
  const std::uint32_t outputs = div_up(cout, kSide) * kMatrixHalves * (gate ? kGateRows * columns : 1);
  return std::max(inputs, outputs);
}

bool MatrixWinoShape::splits(bool gate) const {
  // Below 64 channels without a gate, the barrier that it adds costs more than it saves (R9700).
  constexpr std::uint32_t kWide = 64;
  return held && batch == 1 && in_step() && (gate || cin >= kWide);
}

bool MatrixWinoShape::in_step() const {
  const std::uint32_t in = div_up(cin, kSide), out = div_up(cout, kSide);
  return in <= out || in % out == 0;
}

std::uint32_t MatrixWinoShape::parts(bool gate) const {
  return splits(gate) ? div_up(div_up(cin, kSide), div_up(cout, kSide)) : 1;
}

std::optional<MatrixWinoShape> matrix_wino_shape(const lower::Graph& graph, const lower::Node& node,
                                                 const Target& target, std::uint32_t columns,
                                                 std::uint32_t batch, std::uint32_t teams) {
  if (!target.matrix_units || matrix_subgroup(target) != kLanes) return std::nullopt;
  const std::optional<WinoLayer> layer = wino_layer(graph, node);
  if (!layer || !layer->covered_by(kWinoRows * batch, kSide * columns)) return std::nullopt;
  if (teams == 0 || (teams > 1 && layer->cout % (kSide * teams) != 0)) return std::nullopt;
  const MatrixWinoShape shape{.cin = layer->cin,
                              .cout = layer->cout / teams,
                              .columns = columns,
                              .batch = batch,
                              .held = target.matrix_columns_held};
  if (shape.invocations() > target.max_workgroup_invocations ||
      shape.shared_bytes() > target.max_shared_memory)
    return std::nullopt;
  return shape;
}

namespace {

// The estimated time of a layer whose output channels go to so many groups per tile: the subgroups of the
// busiest unit, longer the fewer they are to transform the input of a group.
double teams_cost(const WinoLayer& layer, std::uint32_t columns, std::uint32_t batch, std::uint32_t units,
                  std::uint32_t teams) {
  constexpr std::uint32_t kVectorUnits = 4;    // of a unit, that each run a subgroup at a time
  constexpr std::uint32_t kTransformCost = 2;  // of the input of the group, in subgroups of products
  const std::uint32_t groups =
      layer.images * div_up(layer.height, kWinoRows * batch) * div_up(layer.width, kSide * columns);
  const std::uint32_t members = layer.cout / kSide / teams;
  const std::uint32_t subgroups = std::max(kVectorUnits, div_up(groups * teams, units) * members);
  return static_cast<double>(subgroups * (members + kTransformCost)) / members;
}

}  // namespace

std::uint32_t matrix_wino_teams(const WinoLayer& layer, std::uint32_t columns, std::uint32_t batch,
                                std::uint32_t units) {
  const std::uint32_t tiles = layer.cout / kSide;
  if (units == 0 || layer.cout % kSide != 0) return 1;
  const auto cost = [&](std::uint32_t teams) { return teams_cost(layer, columns, batch, units, teams); };
  std::uint32_t best = 1;
  for (std::uint32_t teams = 2; teams <= tiles; ++teams)
    if (tiles % teams == 0 && cost(teams) < 0.9 * cost(best)) best = teams;
  return best;
}

std::uint32_t matrix_wino_other_teams(const WinoLayer& layer, std::uint32_t columns, std::uint32_t batch,
                                      std::uint32_t units) {
  constexpr double kNear = 1.25;
  const std::uint32_t tiles = layer.cout / kSide;
  if (units == 0 || layer.cout % kSide != 0) return 0;
  const auto cost = [&](std::uint32_t teams) { return teams_cost(layer, columns, batch, units, teams); };
  const std::uint32_t chosen = matrix_wino_teams(layer, columns, batch, units);
  std::uint32_t other = 0;
  for (std::uint32_t teams = 1; teams <= tiles; ++teams) {
    if (teams == chosen || tiles % teams != 0 || cost(teams) > kNear * cost(chosen)) continue;
    if (other == 0 || cost(teams) < cost(other)) other = teams;
  }
  return other;
}

// --- Candidates ---

namespace {

// Does the kernel write the outputs of the node, or of the gate that it computes, by packs of eight channels
// (PACKED and store_gated of the shader)?
bool stores_packs(const lower::Graph& graph, const lower::Node& node) {
  const lower::Epilogue& e = std::get<lower::ConvAttrs>(node.attrs).epilogue;
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  return y.type == lower::DataType::F16 && y.layout == lower::Layout::Nhwc16 && y.dims[1] % kSide == 0 &&
         e.space <= 1 && !e.residual && e.act != lower::Activation::PRelu;
}

// Does it write the 4 × 4 values that each pixel has in the three planes of an image (PLANES of the shader)?
bool stores_planes(const lower::Graph& graph, const lower::Node& node) {
  constexpr std::uint32_t kCells = 4;
  constexpr std::int64_t kPlanes = 3;
  const lower::Epilogue& e = std::get<lower::ConvAttrs>(node.attrs).epilogue;
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  return y.type == lower::DataType::F16 && y.layout == lower::Layout::Nchw && y.dims[1] == kPlanes &&
         e.space == kCells && e.space_mode == lower::BlockMode::Crd && !e.residual && !e.gate &&
         e.act == lower::Activation::None;
}

}  // namespace

void add_matrix_wino_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                                std::vector<KernelChoice>& out) {
  if (!target.matrix_wino) return;
  std::vector<std::string_view> forms{kMatrixWino};
  if (target.matrix_f16_acc)
    forms.insert(target.matrix_float_pace ? forms.end() : forms.begin(), kMatrixWinoAcc16);
  const std::uint32_t held = target.matrix_columns_held ? 1 : 0;
  std::array tiles{std::array{4U, 1U}, std::array{2U, 2U}, std::array{2U, 1U}};
  // Beyond half of the shared memory of a Radeon's compute unit, a group has the unit for itself: twice as
  // many groups of half the width fill the card better.
  constexpr std::uint32_t kHalfUnit = 32768;
  // The gate that ends a block of SPAN needs every output of the Conv in one group.
  // The compute units of a Radeon go by two, which run the groups together (WGP).
  const std::optional<WinoLayer> layer = wino_layer(graph, node);
  const bool shares = layer && !fused_gate(graph, static_cast<std::size_t>(&node - graph.nodes.data()), {});
  const auto teams_of = [&](std::uint32_t columns, std::uint32_t batch) {
    return shares ? matrix_wino_teams(*layer, columns, batch, target.compute_units / 2) : 1U;
  };
  const auto wide = matrix_wino_shape(graph, node, target, 4, 1, teams_of(4, 1));
  if (wide && wide->shared_bytes() > kHalfUnit) std::ranges::reverse(tiles);
  const auto add = [&](std::uint32_t columns, std::uint32_t batch, std::uint32_t teams) {
    if (!matrix_wino_shape(graph, node, target, columns, batch, teams)) return false;
    std::vector<std::uint32_t> tuning{columns, batch, held};
    if (teams > 1) tuning.push_back(teams);
    for (const std::string_view form : forms) out.push_back({.variant = std::string(form), .tuning = tuning});
    return true;
  };
  std::optional<std::array<std::uint32_t, 2>> usual;
  for (const auto& [columns, batch] : tiles)
    if (add(columns, batch, teams_of(columns, batch)) && !usual) usual = {columns, batch};
  if (!usual || !shares) return;
  const auto [columns, batch] = *usual;
  if (const std::uint32_t other = matrix_wino_other_teams(*layer, columns, batch, target.compute_units / 2))
    add(columns, batch, other);
}

std::optional<KernelChoice> matrix_wino_in_waves(const lower::Graph& graph, const lower::Node& node,
                                                 const Target& target) {
  constexpr std::uint32_t kColumns = 4;
  constexpr std::uint32_t kBatch = 1;
  if (!target.matrix_wino || !matrix_wino_shape(graph, node, target, kColumns, kBatch)) return std::nullopt;
  const bool planes = stores_planes(graph, node);
  if (graph.tensors[node.outputs[0]].dims[0] != 1 || (!planes && !stores_packs(graph, node)))
    return std::nullopt;
  // The image itself in float sums: float16 ones would round it.
  const bool halves = target.matrix_f16_acc && !target.matrix_float_pace && !planes;
  return KernelChoice{.variant = std::string(halves ? kMatrixWinoAcc16 : kMatrixWino),
                      .tuning = {kColumns, kBatch, target.matrix_columns_held ? 1U : 0U}};
}

// --- Weights ---

std::vector<std::byte> matrix_wino_weights(const lower::Tensor& w, std::uint32_t columns) {
  const auto cout = static_cast<std::uint32_t>(w.dims[0]);
  const auto cin = static_cast<std::uint32_t>(w.dims[1]);
  const std::uint32_t out_tiles = div_up(cout, kSide);
  const std::uint32_t in_tiles = div_up(cin, kSide);
  const std::uint32_t column_points = columns + 2;
  constexpr std::size_t kTileValues = std::size_t{kSide} * kSide;
  std::vector<std::byte> out(std::size_t{kWinoRowPoints} * column_points * in_tiles * out_tiles *
                             kTileValues * 2);
  for (std::uint32_t o = 0; o < cout; ++o) {
    for (std::uint32_t i = 0; i < cin; ++i) {
      const WinoPoints points = wino_points(w, o, i, columns);
      const std::size_t place = (std::size_t{o % kSide} * kSide) + (i % kSide);
      for (std::uint32_t r = 0; r < kWinoRowPoints; ++r) {
        for (std::uint32_t p = 0; p < column_points; ++p) {
          const std::size_t tile =
              ((((std::size_t{r} * column_points) + p) * in_tiles + (i / kSide)) * out_tiles) + (o / kSide);
          std::memcpy(out.data() + (((tile * kTileValues) + place) * 2), &points[r][p], 2);
        }
      }
    }
  }
  return out;
}

namespace {

// As add_matrix_wino_candidates makes it.
bool complete_tuning(std::span<const std::uint32_t> tuning) {
  return (tuning.size() == 3 || tuning.size() == 4) && (tuning[0] == 2 || tuning[0] == 4) && tuning[1] != 0 &&
         tuning[2] <= 1;
}

// The biases as matrices: 16 identical rows, that of each Conv in turn, of so many outputs.
std::vector<std::byte> bias_matrix(std::span<const lower::Tensor* const> biases, std::uint32_t outputs) {
  std::vector<std::byte> row;
  for (const lower::Tensor* bias : biases)
    std::ranges::copy(channel_floats(bias, outputs), std::back_inserter(row));
  std::vector<std::byte> out;
  out.reserve(row.size() * kSide);
  for (std::uint32_t r = 0; r < kSide; ++r) out.insert(out.end(), row.begin(), row.end());
  return out;
}

}  // namespace
}  // namespace detail

// --- Lowering ---

std::expected<void, Refusal> Lowerer::conv_matrix_wino(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  const bool acc16 = choice.variant == detail::kMatrixWinoAcc16;
  if (!detail::complete_tuning(choice.tuning))
    return detail::refuse_node(RefusalCode::InputMismatch, n, "incomplete matrix_wino tuning");
  const std::uint32_t columns = choice.tuning[0];
  const std::uint32_t batch = choice.tuning[1];
  const std::uint32_t teams = choice.tuning.size() == 4 ? choice.tuning[3] : 1;
  auto shape = detail::matrix_wino_shape(graph_, n, target_, columns, batch, teams);
  if (shape) shape->held = choice.tuning[2] == 1;
  if (!shape || shape->shared_bytes() > target_.max_shared_memory || (acc16 && !target_.matrix_f16_acc))
    return detail::refuse_node(RefusalCode::FeatureUnavailable, n,
                               "matrix Winograd unavailable for this node");
  auto conv = wino_conv(index, teams == 1 && shape->shared_bytes(true) <= target_.max_shared_memory,
                        {columns, shape->invocations(), batch, choice.tuning[2]});
  if (!conv) return std::unexpected(conv.error());
  conv->constants.push_back(shape->splits(conv->gate.has_value()) ? 1U : 0U);
  conv->constants.push_back(shape->parts(conv->gate.has_value()));
  conv->constants.push_back(teams);
  // The gate's weights behind those of the Conv, its bias beside the other.
  std::vector<std::byte> weights = detail::matrix_wino_weights(*conv->w, columns);
  const std::uint32_t c = detail::div_up(shape->cout * teams, detail::kSide) * detail::kSide;
  if (conv->w1 != nullptr)
    std::ranges::copy(matrix_weights_columns(*conv->w1, c, c), std::back_inserter(weights));
  std::vector<std::byte> biases = detail::bias_matrix(conv->biases, c);
  // Any rows of one image, stored by packs, may run in waves; the block that absorbs a gate is read and
  // written like the gate.
  const lower::Node& last = conv->gate ? graph_.nodes[*conv->gate] : n;
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(last.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const Desc4 outputs = conv->outputs;
  const std::uint32_t group_rows = detail::kWinoRows * batch;
  BandDispatch band{.dispatch = program_.dispatches.size(),
                    .push = {.to = outputs.h,
                             .output = detail::whole_rows(outputs),
                             .sources = {detail::whole_rows(x->desc), detail::whole_rows(outputs)}},
                    .sources = {{{.tensor = n.inputs[lower::kConvX], .binding = 0, .radius = 1}}},
                    .output = {.tensor = last.outputs[0], .binding = 5},
                    .height = outputs.h,
                    .row_bytes = outputs.w * c * 2,
                    .group_rows = group_rows,
                    .last_node = static_cast<std::uint32_t>(conv->gate.value_or(index))};
  if (conv->gate) {
    band.sources[1] = {.tensor = last.inputs[lower::kConvResidual], .binding = 4, .in_place = true};
    band.unwritten = n.outputs[0];
  }
  emit_wino(index, std::move(*conv), acc16 ? "net_conv_matrix_wino_acc16" : "net_conv_matrix_wino_f16",
            std::move(weights), std::move(biases), band.push.words(),
            {detail::div_up(outputs.w, detail::kSide * columns), detail::div_up(outputs.h, group_rows),
             outputs.n * teams});
  if (target_.subgroup_size != detail::kLanes) program_.dispatches.back().subgroup = detail::kLanes;
  if (teams > 1) return {};
  if (outputs.n == 1 && detail::stores_planes(graph_, last)) {
    band.push.output = {.rows = outputs.h};
    band.row_bytes = 0;
    program_.dispatches.back().push = band.push.words();
    bands_.push_back(band);
  } else if (outputs.n == 1 && detail::stores_packs(graph_, last)) {
    bands_.push_back(band);
  }
  return {};
}

}  // namespace kirari::gpu::vk::net
