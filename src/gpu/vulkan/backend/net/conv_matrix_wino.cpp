// The matrix_wino variants of a float16 Conv; the contract is in conv_matrix_wino.h.
#include "gpu/vulkan/backend/net/conv_matrix_wino.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <iterator>
#include <span>
#include <string>
#include <utility>

#include "gpu/vulkan/backend/net/conv_matrix.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "gpu/vulkan/backend/net/wino_conv.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

constexpr std::uint32_t kLanes = 32;       // of a subgroup
constexpr std::uint32_t kSide = 16;        // of a matrix: tiles, input or output channels
constexpr std::uint32_t kStagePoints = 2;  // row points of a stage

}  // namespace

// --- Shape ---

std::uint32_t MatrixWinoShape::invocations() const {
  return div_up(cout, kSide) * kLanes;
}

std::uint32_t MatrixWinoShape::shared_bytes(bool gate) const {
  constexpr std::uint32_t kMatrixHalves = kSide * kSide * 2;  // bytes of a float16 matrix
  const std::uint32_t inputs = batch * div_up(cin, kSide) * kStagePoints * (columns + 2) * kMatrixHalves;
  const std::uint32_t outputs =
      div_up(cout, kSide) * kMatrixHalves * (gate ? batch * kWinoRows * columns : 2);
  return std::max(inputs, outputs);
}

std::optional<MatrixWinoShape> matrix_wino_shape(const lower::Graph& graph, const lower::Node& node,
                                                 const Target& target, std::uint32_t columns,
                                                 std::uint32_t batch) {
  if (!target.matrix_units || matrix_subgroup(target) != kLanes) return std::nullopt;
  const std::optional<WinoLayer> layer = wino_layer(graph, node);
  if (!layer || !layer->covered_by(kWinoRows * batch, kSide * columns)) return std::nullopt;
  const MatrixWinoShape shape{.cin = layer->cin, .cout = layer->cout, .columns = columns, .batch = batch};
  if (shape.invocations() > target.max_workgroup_invocations ||
      shape.shared_bytes() > target.max_shared_memory)
    return std::nullopt;
  return shape;
}

// --- Candidates ---

void add_matrix_wino_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                                std::vector<KernelChoice>& out) {
  if (!target.matrix_wino) return;
  std::vector<std::string_view> forms{kMatrixWino};
  // AMD's units sum in float at the pace of float16, NVIDIA's at half of it.
  if (target.matrix_f16_acc)
    forms.insert(target.matrix_b_columns ? forms.end() : forms.begin(), kMatrixWinoAcc16);
  const std::uint32_t by_column = target.matrix_b_columns ? 1 : 0;
  for (const auto& [columns, batch] : {std::array{4U, 1U}, std::array{2U, 2U}, std::array{2U, 1U}}) {
    if (!matrix_wino_shape(graph, node, target, columns, batch)) continue;
    for (const std::string_view form : forms)
      out.push_back({.variant = std::string(form), .tuning = {columns, batch, by_column}});
  }
}

// --- Weights ---

std::vector<std::byte> matrix_wino_weights(const lower::Tensor& w, std::uint32_t columns, bool by_column) {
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
      const std::size_t place = by_column ? (std::size_t{o % kSide} * kSide) + (i % kSide)
                                          : (std::size_t{i % kSide} * kSide) + (o % kSide);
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
  if (choice.tuning.size() != 3 || (choice.tuning[0] != 2 && choice.tuning[0] != 4) ||
      choice.tuning[1] == 0 || choice.tuning[2] > 1)
    return detail::refuse_node(RefusalCode::InputMismatch, n, "incomplete matrix_wino tuning");
  const std::uint32_t columns = choice.tuning[0];
  const std::uint32_t batch = choice.tuning[1];
  const bool by_column = choice.tuning[2] == 1;
  const auto shape = detail::matrix_wino_shape(graph_, n, target_, columns, batch);
  if (!shape || (acc16 && !target_.matrix_f16_acc))
    return detail::refuse_node(RefusalCode::FeatureUnavailable, n,
                               "matrix Winograd unavailable for this node");
  auto conv = wino_conv(index, shape->shared_bytes(true) <= target_.max_shared_memory,
                        {columns, shape->invocations(), batch, choice.tuning[2]});
  if (!conv) return std::unexpected(conv.error());
  // The gate's weights behind those of the Conv, its bias beside the other.
  std::vector<std::byte> weights = detail::matrix_wino_weights(*conv->w, columns, by_column);
  const std::uint32_t c = detail::div_up(shape->cout, detail::kSide) * detail::kSide;
  if (conv->w1 != nullptr)
    std::ranges::copy(
        by_column ? matrix_weights_columns(*conv->w1, c, c) : matrix_weights_tiled(*conv->w1, c, c),
        std::back_inserter(weights));
  std::vector<std::byte> biases = detail::bias_matrix(conv->biases, c);
  const Desc4 y = conv->outputs;
  emit_wino(
      index, std::move(*conv), acc16 ? "net_conv_matrix_wino_acc16" : "net_conv_matrix_wino_f16",
      std::move(weights), std::move(biases),
      {detail::div_up(y.w, detail::kSide * columns), detail::div_up(y.h, detail::kWinoRows * batch), y.n});
  if (target_.subgroup_size != detail::kLanes) program_.dispatches.back().subgroup = detail::kLanes;
  return {};
}

}  // namespace kirari::gpu::vk::net
