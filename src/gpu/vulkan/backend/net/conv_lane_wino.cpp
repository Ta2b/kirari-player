// The lane_wino variants of a float16 Conv; the contract is in conv_lane_wino.h.
#include "gpu/vulkan/backend/net/conv_lane_wino.h"

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <string>
#include <utility>

#include "gpu/vulkan/backend/net/conv_resident.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "gpu/vulkan/backend/net/wino_conv.h"
#include "kernels/ref/half.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

constexpr std::uint32_t kPack = 8;         // channels of a pack, 16 bytes in float16
constexpr std::uint32_t kTile = 16;        // channels of a tile of the network's tensors
constexpr std::uint32_t kAcross = 16;      // tiles of a group side by side
constexpr std::uint32_t kStagePoints = 2;  // row points of a stage
// Beyond, the waves of a group share the registers of the lanes: ACO grants 128 of them instead of 256, and
// the pixels of a tile alone take that.
constexpr std::uint32_t kMaxInvocations = 256;

}  // namespace

// --- Shape ---

std::uint32_t LaneWinoShape::in_packs() const {
  return div_up(cin, kTile) * (kTile / kPack);
}
std::uint32_t LaneWinoShape::out_packs() const {
  return div_up(cout, kTile) * (kTile / kPack);
}
std::uint32_t LaneWinoShape::subgroups() const {
  return out_packs() * kPack / outs;
}
std::uint32_t LaneWinoShape::invocations() const {
  return subgroups() * lanes;
}
std::uint32_t LaneWinoShape::shared_bytes(bool gate) const {
  constexpr std::uint32_t kPackBytes = kPack * 2;
  const std::uint32_t inputs = kStagePoints * (columns + 2) * (in_packs() / parts);
  const std::uint32_t outputs = gate ? columns * out_packs() : 0;
  return std::max(inputs, outputs) * lanes * kPackBytes;
}

namespace {

// Settings that the kernel reads, on this device.
bool settings_suit(const LaneWinoShape& s, const Target& target) {
  const auto one_of = [](std::uint32_t v, std::initializer_list<std::uint32_t> known) {
    return std::ranges::contains(known, v);
  };
  return one_of(s.columns, {2, 4}) && one_of(s.lanes, {16, 32, 64}) && one_of(s.outs, {4, 8, 16}) &&
         s.parts != 0 && target.subgroup_min != 0 && target.subgroup_min <= s.lanes &&
         s.lanes <= target.subgroup_max;
}

}  // namespace

std::optional<LaneWinoShape> lane_wino_shape(const lower::Graph& graph, const lower::Node& node,
                                             const Target& target, LaneWinoShape shape) {
  if (!target.lane_wino || !settings_suit(shape, target)) return std::nullopt;
  const std::optional<WinoLayer> layer = wino_layer(graph, node);
  if (!layer || !layer->covered_by(kWinoRows * shape.lanes / kAcross, kAcross * shape.columns))
    return std::nullopt;
  shape.cin = layer->cin;
  shape.cout = layer->cout;
  if (div_up(shape.cin, kTile) % shape.parts != 0 ||
      shape.invocations() > std::min(kMaxInvocations, target.max_workgroup_invocations) ||
      shape.shared_bytes() > target.max_shared_memory)
    return std::nullopt;
  return shape;
}

// --- Candidates ---

void add_lane_wino_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                              std::vector<KernelChoice>& out) {
  if (!target.lane_wino) return;
  const std::uint32_t lanes = resident_lanes(target);
  // Paired products take two inputs each, packed ones two outputs. With float16 sums, however short, tiles of
  // four columns fail the end-to-end gate on SPAN (docs/engines.md).
  struct Form {
    std::string_view variant;
    std::uint32_t columns;
    std::uint32_t outs;
    bool offered;
  };
  for (const auto& [variant, columns, outs, offered] :
       {Form{kLaneWino, 4, 8, target.f16_dot2}, Form{kLaneWinoPacked, 2, 16, target.f16_math}}) {
    if (!offered) continue;
    // In as few parts as shared memory allows: each one computes the output transform again.
    for (std::uint32_t parts = 1; parts <= 4; ++parts) {
      if (!lane_wino_shape(graph, node, target,
                           {.columns = columns, .lanes = lanes, .outs = outs, .parts = parts}))
        continue;
      out.push_back({.variant = std::string(variant), .tuning = {columns, lanes, outs, parts}});
      break;
    }
  }
}

// --- Weights ---

std::vector<std::byte> lane_wino_weights(const lower::Tensor& w, const lower::Tensor* w1,
                                         const LaneWinoShape& shape, bool packed) {
  const std::uint32_t outs = shape.outs;
  const std::size_t pack_halves = std::size_t{kPack} * outs;
  const std::uint32_t points = kWinoRowPoints * (shape.columns + 2);
  const std::size_t gate_packs = points * std::size_t{shape.in_packs()};
  std::vector<std::byte> out((gate_packs + (w1 != nullptr ? shape.out_packs() : 0)) * shape.subgroups() *
                             pack_halves * 2);
  // The weight from channel i, of the packs that begin at first, to output o.
  const auto place = [&](std::size_t first, std::uint32_t i, std::uint32_t o, std::uint16_t bits) {
    const std::uint32_t in = i % kPack;
    const std::uint32_t lane_output = o % outs;
    const std::uint32_t half = packed ? (in * outs) + lane_output  // two outputs of an input
                                      : ((((in / 2) * outs) + lane_output) * 2) + (in % 2);
    const std::size_t pack = ((first + (i / kPack)) * shape.subgroups()) + (o / outs);
    std::memcpy(out.data() + (((pack * pack_halves) + half) * 2), &bits, 2);
  };
  for (std::uint32_t o = 0; o < shape.cout; ++o) {
    for (std::uint32_t i = 0; i < shape.cin; ++i) {
      const WinoPoints at = wino_points(w, o, i, shape.columns);
      for (std::uint32_t point = 0; point < points; ++point)
        place(std::size_t{point} * shape.in_packs(), i, o,
              at[point / (shape.columns + 2)][point % (shape.columns + 2)]);
    }
    for (std::uint32_t i = 0; w1 != nullptr && i < shape.cout; ++i)
      place(gate_packs, i, o, kernels::ref::float_to_half(w1->value.f[(std::size_t{o} * shape.cout) + i]));
  }
  return out;
}

namespace {

std::string_view lane_wino_shader(bool packed, bool glsl) {
  if (packed) return "net_conv_lane_wino_f16p";
  return glsl ? "net_conv_lane_wino_dot2g_f16" : "net_conv_lane_wino_dot2_f16";
}

}  // namespace
}  // namespace detail

// --- Lowering ---

std::expected<void, Refusal> Lowerer::conv_lane_wino(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  const bool packed = choice.variant == detail::kLaneWinoPacked;
  if (choice.tuning.size() != 4)
    return detail::refuse_node(RefusalCode::InputMismatch, n, "incomplete lane_wino tuning");
  const auto shape = detail::lane_wino_shape(graph_, n, target_,
                                             {.columns = choice.tuning[0],
                                              .lanes = choice.tuning[1],
                                              .outs = choice.tuning[2],
                                              .parts = choice.tuning[3]});
  if (!shape || (packed ? !target_.f16_math : !target_.f16_dot2))
    return detail::refuse_node(RefusalCode::FeatureUnavailable, n,
                               "Winograd by lanes unavailable for this node");
  auto conv = wino_conv(index, shape->shared_bytes(true) <= target_.max_shared_memory,
                        {shape->columns, shape->invocations(), shape->lanes, shape->parts});
  if (!conv) return std::unexpected(conv.error());
  conv->constants.push_back(shape->outs);
  std::vector<std::byte> weights = detail::lane_wino_weights(*conv->w, conv->w1, *shape, packed);
  std::vector<std::byte> biases;
  for (const lower::Tensor* bias : conv->biases)
    std::ranges::copy(channel_floats(bias, shape->out_packs() * detail::kPack), std::back_inserter(biases));
  const Desc4 y = conv->outputs;
  emit_wino(index, std::move(*conv), detail::lane_wino_shader(packed, target_.f16_dot2_glsl),
            std::move(weights), std::move(biases), {},
            {detail::div_up(y.w, detail::kAcross * shape->columns),
             detail::div_up(y.h, detail::kWinoRows * shape->lanes / detail::kAcross), y.n});
  // Each lane has its tile, each subgroup its outputs: always required, even where it is the driver's size.
  program_.dispatches.back().subgroup = shape->lanes;
  return {};
}

}  // namespace kirari::gpu::vk::net
