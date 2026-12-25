// The wino_resident variants of a float16 Conv; the contract is in conv_resident_wino.h.
#include "gpu/vulkan/backend/net/conv_resident_wino.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/matrix_form.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/tile_place.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "kernels/ref/half.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

constexpr std::uint32_t kLanes = 32;  // of a subgroup
constexpr std::uint32_t kSide = 16;   // of a matrix
constexpr std::size_t kPoints = 4;    // of a row or of a column

// The four points of three taps: 0, 1, -1 and infinity.
std::array<double, kPoints> points(double a, double b, double c) {
  return {a, (a + b + c) / 2, (a - b + c) / 2, c};
}

// The transformed weights by tiles of 16 × 16 halves: [point of the rows][point of the columns][input
// channels / 16][output channels / 16], each by rows of outputs or in columns.
std::vector<std::byte> transformed(const lower::Tensor& w, std::uint32_t cin, std::uint32_t cout,
                                   bool by_column) {
  const std::size_t in_tiles = cin / kSide;
  const std::size_t out_tiles = cout / kSide;
  std::vector<std::uint16_t> out(kPoints * kPoints * cin * cout, 0);
  const auto tap = [&](std::size_t o, std::size_t i, std::size_t y, std::size_t x) {
    return static_cast<double>(w.value.f[(((o * cin) + i) * 9) + (y * 3) + x]);
  };
  for (std::size_t o = 0; o < cout; ++o) {
    for (std::size_t i = 0; i < cin; ++i) {
      std::array<std::array<double, kPoints>, 3> rows{};  // by column of taps
      for (std::size_t x = 0; x < 3; ++x) rows[x] = points(tap(o, i, 0, x), tap(o, i, 1, x), tap(o, i, 2, x));
      const std::size_t in_tile = tile_place(i % kSide, o % kSide, by_column);
      for (std::size_t y = 0; y < kPoints; ++y) {
        const std::array<double, kPoints> both = points(rows[0][y], rows[1][y], rows[2][y]);
        for (std::size_t x = 0; x < kPoints; ++x) {
          const std::size_t tile =
              (((((y * kPoints) + x) * in_tiles) + (i / kSide)) * out_tiles) + (o / kSide);
          out[(tile * kSide * kSide) + in_tile] = kernels::ref::float_to_half(static_cast<float>(both[x]));
        }
      }
    }
  }
  std::vector<std::byte> bytes(out.size() * sizeof(std::uint16_t));
  std::memcpy(bytes.data(), out.data(), bytes.size());
  return bytes;
}

}  // namespace

std::uint32_t ResidentWinoShape::shared_bytes() const {
  constexpr std::uint32_t kPack = 16;  // bytes of a uvec4
  constexpr std::uint32_t kTile = 32;  // uvec4 of a matrix
  const std::uint32_t pitch = (4 * chunk) + 1;
  const std::uint32_t columns = (4 * kSide * pitch) + pitch;
  const std::uint32_t sums = parts * 4 * 2 * outs * kTile;
  return ((2 * columns) + (chunk == in_tiles() ? 2 * sums : sums)) * kPack;
}

namespace {

// Float16 values by pixels, in whole tiles of channels.
bool whole_tiles(const lower::Tensor& t) {
  return t.known && t.dims.size() == 4 && t.type == lower::DataType::F16 &&
         t.layout == lower::Layout::Nhwc16 && t.dims[1] % kSide == 0;
}

bool centred_3x3(const Window& win) {
  return win.kh == 3 && win.kw == 3 && win.sh == 1 && win.sw == 1 && win.dh == 1 && win.dw == 1 &&
         win.pt == 1 && win.pl == 1;
}

}  // namespace

bool resident_wino_suits(const lower::Graph& graph, const lower::Node& node) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (node.op != lower::OpKind::Conv || attrs == nullptr || attrs->group != 1 ||
      constant_input(graph, node, lower::kConvW) == nullptr)
    return false;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (!whole_tiles(x) || !whole_tiles(y) || x.dims[2] != y.dims[2] || x.dims[3] != y.dims[3]) return false;
  const auto win = conv_window(graph, node);
  const lower::Epilogue& end = attrs->epilogue;
  return win && centred_3x3(*win) && end.act != lower::Activation::PRelu && !end.gate && end.space <= 1;
}

std::optional<KernelChoice> resident_wino_choice(const lower::Graph& graph, const lower::Node& node,
                                                 const Target& target) {
  if (!resident_wino_suits(graph, node)) return std::nullopt;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  ResidentWinoShape s{.cin = static_cast<std::uint32_t>(x.dims[1]),
                      .cout = static_cast<std::uint32_t>(y.dims[1])};
  // At 192 channels the direct products are as fast, and more precise (63.0 against 65.0 µs, L4 at 900 MHz).
  if (s.in_tiles() >= 12) return std::nullopt;
  // A subgroup holds some thirty-two tiles of weights beside its sums; the fewer steps a unit takes, the
  // fewer barriers (best cuts on an L4).
  constexpr std::uint32_t kHeld = 32;
  s.outs = 8 * s.in_tiles() <= kHeld && s.out_tiles() % 2 == 0 ? 2 : 1;
  s.parts = 4 * s.in_tiles() * s.outs > kHeld ? 2 : 1;
  for (const std::uint32_t chunk : {1U, 2U, 4U}) {
    ResidentWinoShape larger = s;
    larger.chunk = chunk;
    if (larger.whole() && larger.shared_bytes() <= target.max_shared_memory) s.chunk = chunk;
  }
  if (!s.whole() || s.held() > 36 || s.shared_bytes() > target.max_shared_memory ||
      s.subgroups() * kLanes > target.max_workgroup_invocations)
    return std::nullopt;
  constexpr std::uint32_t kUnits = 32;     // of a card that does not say
  constexpr std::uint32_t kSubgroups = 8;  // that a unit runs at once
  const std::uint32_t units = target.compute_units == 0 ? kUnits : target.compute_units;
  s.groups = std::max(1U, kSubgroups * units / (s.subgroups() * s.splits()));
  return KernelChoice{.variant = std::string(kResidentWino),
                      .tuning = {s.outs, s.parts, s.chunk, s.groups, target.weights_columns ? 1U : 0U}};
}

}  // namespace detail

std::expected<void, Refusal> Lowerer::conv_resident_wino(std::size_t index, const KernelChoice& choice) {
  using detail::kLanes;
  using detail::kSide;
  const lower::Node& n = graph_.nodes[index];
  if (choice.tuning.size() != 5 || !detail::resident_wino_suits(graph_, n))
    return detail::refuse_node(RefusalCode::InputMismatch, n, "wino_resident does not suit it");
  const auto& attrs = std::get<lower::ConvAttrs>(n.attrs);
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const Desc4 yc = detail::result_desc(y->desc, attrs.epilogue);
  const auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  const detail::ResidentWinoShape s{.cin = x->desc.c,
                                    .cout = yc.c,
                                    .outs = choice.tuning[0],
                                    .parts = choice.tuning[1],
                                    .chunk = choice.tuning[2],
                                    .groups = choice.tuning[3]};
  if (!s.whole() || s.groups == 0)
    return detail::refuse_node(RefusalCode::InputMismatch, n, "wino_resident tuning");
  detail::ConvConstants e;
  const auto residual = conv_residual(n, attrs.epilogue, e);
  if (!residual) return std::unexpected(residual.error());
  const auto slope = prelu_slope(n, attrs.epilogue, yc.c);
  if (!slope) return std::unexpected(slope.error());
  const bool same =
      e.residual == 1 && n.inputs[lower::kConvResidual] == n.inputs[lower::kConvX] && s.cin == s.cout;
  if (e.residual > 1 || (e.residual == 1 && !same && (e.tr != 1 || e.lr != 1)))
    return detail::refuse_node(RefusalCode::InputMismatch, n, "wino_resident: residual");
  std::vector<std::uint32_t> constants = detail::conv_constants(x->desc, x->type, yc, y->type, *win, 1, e);
  constants.insert(constants.end(),
                   {s.outs, s.subgroups() * kLanes, s.parts, choice.tuning[4], s.chunk, same ? 1U : 0U});
  const Binding w{.kind = BindingKind::Blob,
                  .index = add_blob(detail::transformed(*constant_input(graph_, n, lower::kConvW), s.cin,
                                                        s.cout, choice.tuning[4] == 1))};
  const Binding b{.kind = BindingKind::Blob,
                  .index = add_blob(channel_floats(constant_input(graph_, n, lower::kConvB), s.cout))};
  const MatrixForm form = target_.matrix_units ? matrix_form(target_) : MatrixForm::Emulated;
  emit(index,
       matrix_shader(choice.variant == detail::kResidentWinoAcc16 ? "net_conv_resident_wino_acc16"
                                                                  : "net_conv_resident_wino_f16",
                     form),
       std::move(constants), {x->binding, w, b, *slope, *residual, y->binding}, {},
       {s.groups, s.splits(), 1});
  if (target_.subgroup_size != kLanes) program_.dispatches.back().subgroup = matrix_form_subgroup(form);
  return {};
}

}  // namespace kirari::gpu::vk::net
