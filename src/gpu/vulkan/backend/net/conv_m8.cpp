// The coopmat_m8 variant of a float16 Conv; the contract is in conv_m8.h.
#include "gpu/vulkan/backend/net/conv_m8.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <utility>
#include <variant>

#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "kernels/ref/half.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

constexpr std::uint32_t kInputs = 16;                     // of a product
constexpr std::uint32_t kOutputs = 8;                     // of a product
constexpr std::uint32_t kPairs = kInputs / 2 * kOutputs;  // of weights in a product
// A row of pixels takes a register of float sums per output channel: half of the 128 of a thread, the rest
// for the inputs and the weights on their way. Every shape compiles without spilling (Mesa 26.3: Arc A, Arc
// B, Lunar Lake).
constexpr std::uint32_t kMaxSums = 64;

}  // namespace

// --- Shape ---

std::uint32_t MatrixM8Shape::in_tiles() const {
  return div_up(cin, kInputs);
}
std::uint32_t MatrixM8Shape::out_packs() const {
  return div_up(cout, 2 * kOutputs) * 2;
}
std::uint32_t MatrixM8Shape::groups() const {
  return out_packs() * kOutputs / outs;
}

std::optional<MatrixM8Shape> matrix_m8_shape(const lower::Graph& graph, const lower::Node& node,
                                             const Target& target, std::uint32_t rows, std::uint32_t outs) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (node.op != lower::OpKind::Conv || attrs == nullptr || target.matrix_m8 == 0 || attrs->group != 1 ||
      constant_input(graph, node, lower::kConvW) == nullptr)
    return std::nullopt;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (!x.known || !y.known || x.dims.size() != 4 || y.dims.size() != 4 || x.type != lower::DataType::F16 ||
      x.layout != lower::Layout::Nhwc16)
    return std::nullopt;
  const auto win = conv_window(graph, node);
  if (!win) return std::nullopt;
  const MatrixM8Shape shape{
      .kh = win->kh,
      .kw = win->kw,
      .cin = static_cast<std::uint32_t>(x.dims[1]),
      .cout = static_cast<std::uint32_t>(lower::conv_result_dims(y.dims, attrs->epilogue)[1]),
      .lanes = target.matrix_m8,
      .rows = rows,
      .outs = outs};
  if (rows == 0 || outs == 0 || outs % kOutputs != 0 || std::uint64_t{rows} * outs > kMaxSums ||
      shape.out_packs() * kOutputs % outs != 0)
    return std::nullopt;
  return shape;
}

// --- Candidates ---

void add_matrix_m8_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                              std::vector<KernelChoice>& out) {
  // Two rows of 32 outputs read the fewest bytes per product: two of inputs for four of weights that serve
  // twice. A 1 × 1 reads each input once: as many outputs as possible for it.
  const auto any = matrix_m8_shape(graph, node, target, 1, kOutputs);
  if (!any) return;
  const bool pointwise = any->kh * any->kw == 1;
  for (const std::uint32_t rows : pointwise ? std::array{1U, 2U, 4U} : std::array{2U, 1U, 4U}) {
    for (std::uint32_t outs = kMaxSums / rows; outs >= kInputs; outs -= kOutputs) {
      if (!matrix_m8_shape(graph, node, target, rows, outs)) continue;
      out.push_back({.variant = std::string(kMatrixM8), .tuning = {rows, outs}});
      break;
    }
  }
}

// --- Weights ---

std::vector<std::byte> matrix_m8_weights(const lower::Tensor& w, const MatrixM8Shape& shape) {
  // Of the matrix, a lane holds the pairs that the XMX wants in its registers (ANV, Mesa 26.3): with 16
  // lanes, one row out of two, the pair of its rank in its eight; with 8 lanes, every row.
  const std::uint32_t rows_apart = shape.lanes / 8;
  const std::uint32_t held = kPairs / shape.lanes;
  std::vector<std::byte> out(std::size_t{shape.kh} * shape.kw * shape.in_tiles() * shape.out_packs() *
                             kPairs * 4);
  const float* weight = w.value.f.data();
  for (std::uint32_t o = 0; o < shape.cout; ++o) {
    const std::uint32_t row = o % kOutputs;
    for (std::uint32_t i = 0; i < shape.cin; ++i) {
      const std::uint32_t lane = (i % kInputs / 2) + (row % rows_apart * 8);
      const std::uint32_t pair = (lane * held) + (row / rows_apart);
      for (std::uint32_t ky = 0; ky < shape.kh; ++ky) {
        for (std::uint32_t kx = 0; kx < shape.kw; ++kx) {
          const std::size_t step = (((std::size_t{ky} * shape.in_tiles()) + (i / kInputs)) * shape.kw) + kx;
          const std::size_t place = (((step * shape.out_packs()) + (o / kOutputs)) * kPairs) + pair;
          const std::uint16_t bits = kernels::ref::float_to_half(*weight++);
          std::memcpy(out.data() + (place * 4) + (std::size_t{i % 2} * 2), &bits, 2);
        }
      }
    }
  }
  return out;
}

}  // namespace detail

// --- Lowering ---

std::expected<void, Refusal> Lowerer::conv_matrix_m8(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  if (choice.tuning.size() != 2)
    return detail::refuse_node(RefusalCode::InputMismatch, n, "incomplete coopmat_m8 tuning");
  const auto shape = detail::matrix_m8_shape(graph_, n, target_, choice.tuning[0], choice.tuning[1]);
  if (!shape)
    return detail::refuse_node(RefusalCode::FeatureUnavailable, n,
                               "matrices of eight rows unavailable for this node");
  const auto& attrs = std::get<lower::ConvAttrs>(n.attrs);
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const Desc4 yc = detail::result_desc(y->desc, attrs.epilogue);
  const std::array<std::uint32_t, 3> groups{detail::div_up(yc.w, shape->lanes),
                                            detail::div_up(yc.h, shape->rows), shape->groups() * yc.n};
  if (std::ranges::max(groups) > detail::kMaxGroups)
    return detail::refuse_node(RefusalCode::ShapeInvalid, n, "frame too large for matrices of eight rows");
  const auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());

  detail::ConvConstants e;
  const auto residual = conv_residual(n, attrs.epilogue, e);
  if (!residual) return std::unexpected(residual.error());
  const auto slope = prelu_slope(n, attrs.epilogue, yc.c);
  if (!slope) return std::unexpected(slope.error());
  // Constants 30 to 35: ROWS, the group's invocations, LANES, OUTS, SPACE, SPACE_CRD.
  std::vector<std::uint32_t> constants = detail::conv_constants(x->desc, x->type, yc, y->type, *win, 1, e);
  constants.push_back(shape->rows);
  constants.push_back(shape->lanes);
  constants.push_back(shape->lanes);
  constants.push_back(shape->outs);
  for (const std::uint32_t c : detail::space_constants(attrs.epilogue)) constants.push_back(c);
  const Binding w{
      .kind = BindingKind::Blob,
      .index = add_blob(detail::matrix_m8_weights(*constant_input(graph_, n, lower::kConvW), *shape))};
  const Binding b{.kind = BindingKind::Blob,
                  .index = add_blob(channel_floats(constant_input(graph_, n, lower::kConvB), yc.c))};
  emit(index, std::string(detail::kMatrixM8Shader), std::move(constants),
       {x->binding, w, b, *slope, *residual, y->binding}, {}, groups);
  // Always required, even where it is the driver's size: an Intel driver picks 8, 16 or 32 shader by shader.
  program_.dispatches.back().subgroup = shape->lanes;
  return {};
}

}  // namespace kirari::gpu::vk::net
