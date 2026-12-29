// The held_wino variant of a float16 Conv; the contract is in conv_held_wino.h.
#include "gpu/vulkan/backend/net/conv_held_wino.h"

#include <algorithm>
#include <array>
#include <iterator>
#include <span>
#include <string>
#include <utility>
#include <variant>

#include "gpu/vulkan/backend/net/conv_resident_wino.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "gpu/vulkan/backend/net/weights.h"
#include "kernels/ref/half.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

// 0, ±3/4, ±3/2 and infinity, those of CUDA (kernels/conv/winograd.cuh); 0, 1, -1 and infinity.
constexpr std::size_t kRowPoints = 6;
constexpr std::size_t kColumnPoints = 4;
static_assert(kRowPoints * kColumnPoints == HeldWinoShape::kPoints);

// Three taps at the points of four outputs, then of two.
std::array<double, kRowPoints> along_rows(double a, double b, double c) {
  constexpr double kNear = 0.75;
  constexpr double kFar = 1.5;
  constexpr double kNear2 = kNear * kNear;
  constexpr double kFar2 = kFar * kFar;
  const double even_near = a + (kNear2 * c);
  const double even_far = a + (kFar2 * c);
  constexpr double kNearScale = 2 * kNear2 * (kNear2 - kFar2);
  constexpr double kFarScale = 2 * kFar2 * (kFar2 - kNear2);
  return {a / (kNear2 * kFar2),
          (even_near + (kNear * b)) / kNearScale,
          (even_near - (kNear * b)) / kNearScale,
          (even_far + (kFar * b)) / kFarScale,
          (even_far - (kFar * b)) / kFarScale,
          c};
}
std::array<double, kColumnPoints> along_columns(double a, double b, double c) {
  return {a, (a + b + c) / 2, (a - b + c) / 2, c};
}

}  // namespace

// --- Shape ---

std::uint32_t HeldWinoShape::shared_bytes() const {
  const std::uint32_t spots = kPoints * parts;
  const std::uint32_t taken = packs() * (spots + 1) * 16;      // a uvec4 for eight channels
  const std::uint32_t sums = ((spots * side()) + side()) * 4;  // a word for two
  return slots * across * (taken + sums) * (floats ? 2 : 1);
}

bool HeldWinoShape::whole() const {
  const std::uint32_t takers = (across * cin / 2 + 31) / 32 * 32;
  return parts > 0 && across > 0 && pairs > 0 && run > 0 && (slots == 1 || slots == 2) &&
         cin % (8 * parts) == 0 && packs() <= kMostPacks && cout % (2 * side()) == 0 && side() % pairs == 0 &&
         takers + (across * 2 * side()) <= lanes();
}

// --- Candidates ---

namespace {

// Weights of an invocation, at most: with the pixels of a step and its sums, 170 registers, those that a T4
// has for each of 384 invocations.
constexpr std::uint32_t kMostHeld = 96;
// Under Target::few_registers: 104 to 108 registers of 128 on M1, and 128 to 208 bytes spilled on M4, which
// has 96; with 48 weights, 336 (metal-tt, tools/vk/metal_registers.py).
constexpr std::uint32_t kMostHeldFew = 32;
// Up to there, an invocation takes two pairs of output channels: twice as many products between two barriers
// (T4, 32 channels: 200 µs instead of 232). Above, the T4 gains nothing.
constexpr std::uint32_t kMostPaired = 64;
constexpr std::uint32_t kLanes = 384;  // that a unit runs well at once
constexpr std::uint32_t kMostAcross = 4;
// Registers of sums that wait, beside kMostHeld of weights: with six, the pixels go to memory (T4).
constexpr std::uint32_t kMostWaiting = 4;

std::uint32_t most_held(const Target& target) {
  return target.few_registers ? kMostHeldFew : kMostHeld;
}

constexpr std::uint32_t kPhases = 4;  // the channels of a last layer

// A last layer whose four channels are the phases of an image twice as large.
bool ends_larger(const lower::Graph& graph, const lower::Node& node) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (node.op != lower::OpKind::Conv || attrs == nullptr || attrs->group != 1 ||
      constant_input(graph, node, lower::kConvW) == nullptr)
    return false;
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  const auto halves = [](const lower::Tensor& t, lower::Layout layout) {
    return t.known && t.dims.size() == 4 && t.type == lower::DataType::F16 && t.layout == layout;
  };
  const lower::Epilogue& end = attrs->epilogue;
  if (end.space != 2 || end.act == lower::Activation::PRelu || end.gate || end.residual ||
      !halves(x, lower::Layout::Nhwc16) || x.dims[1] % 16 != 0 || !halves(y, lower::Layout::Nchw))
    return false;
  const auto win = conv_window(graph, node);
  return lower::conv_result_dims(y.dims, end)[1] == kPhases && win && centred_3x3(*win);
}
bool held_wino_suits(const lower::Graph& graph, const lower::Node& node) {
  return resident_wino_suits(graph, node) || ends_larger(graph, node);
}

}  // namespace

HeldWinoShape held_wino_shape(std::uint32_t cin, std::uint32_t cout, bool floats, const Target& target) {
  HeldWinoShape s{.cin = cin, .cout = cout, .floats = floats};
  if (cout == kPhases) {
    // So few products that the pixels rule: enough invocations to bring in those of four cells.
    s.outs = 0, s.parts = std::max(2U, cin / 16);
  }
  while (s.registers() > most_held(target)) s.parts *= 2;
  if (cout != kPhases) {
    s.outs = std::max(1U, 4 / s.parts);
    while (cout / 8 % s.outs != 0) --s.outs;
  }
  if (cout != kPhases && 2 * s.registers() <= std::min(kMostPaired, most_held(target))) s.pairs = 2;
  // Six packs of outputs, which four do not divide: all of them in a group of kLanes invocations, so that
  // each pixel comes in once (T4, 48 channels: 0.40 ms instead of 0.55 by three packs).
  HeldWinoShape six = s;
  six.outs = 6, six.parts = 2, six.pairs = 3, six.run = 4;
  if (cout == 48 && six.whole() && six.registers() <= most_held(target) &&
      six.shared_bytes() <= target.max_shared_memory && six.lanes() <= target.max_workgroup_invocations)
    s = six;
  s.run = s.packs() % 6 == 0 ? 6 : 4;
  const auto widest = [&](std::uint32_t slots) {
    HeldWinoShape wide = s;
    wide.slots = slots;
    for (std::uint32_t across = 2; across <= kMostAcross; ++across) {
      HeldWinoShape larger = wide;
      larger.across = across;
      if (larger.whole() && larger.shared_bytes() <= target.max_shared_memory &&
          larger.registers() + larger.waiting() <= most_held(target) + kMostWaiting)
        wide.across = across;
    }
    return wide;
  };
  // A single cell across, for want of shared memory: the pixels that enter and leave take as long as the
  // products. Better one unit there, and more cells (T4 on floats, 128 channels: 0.54 ms instead of 0.79).
  const HeldWinoShape two = widest(2);
  if (two.across > 1) return two;
  const HeldWinoShape one = widest(1);
  return one.across > 1 || two.shared_bytes() > target.max_shared_memory ? one : two;
}

std::uint32_t held_wino_groups(const HeldWinoShape& shape) {
  return std::max(1U, kLanes / shape.lanes());
}

void add_held_wino_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                              std::vector<KernelChoice>& out) {
  if (!(target.resident || target.resident_floats) || !held_wino_suits(graph, node)) return;
  const lower::Epilogue& end = std::get<lower::ConvAttrs>(node.attrs).epilogue;
  const HeldWinoShape s = held_wino_shape(
      static_cast<std::uint32_t>(graph.tensors[node.inputs[lower::kConvX]].dims[1]),
      static_cast<std::uint32_t>(lower::conv_result_dims(graph.tensors[node.outputs[0]].dims, end)[1]),
      !target.resident, target);
  if (!s.whole() || s.registers() > most_held(target) || s.shared_bytes() > target.max_shared_memory ||
      s.lanes() > target.max_workgroup_invocations)
    return;
  constexpr std::uint32_t kUnits = 32;  // of a card that does not say
  const std::uint32_t units = target.compute_units == 0 ? kUnits : target.compute_units;
  const std::uint32_t groups = units * held_wino_groups(s);
  KernelChoice choice{.variant = std::string(s.floats ? kHeldWinoFloats : kHeldWino),
                      .tuning = {s.outs, s.parts, s.across, s.pairs, s.run, groups}};
  if (s.slots != 2) choice.tuning.push_back(s.slots);
  out.push_back(std::move(choice));
}

// --- Weights ---

std::vector<std::byte> held_wino_weights(const lower::Tensor& w, const HeldWinoShape& s) {
  const std::size_t side = s.side();  // pairs of output channels of a group
  const std::size_t shares = s.cout / (2 * side);
  const std::size_t part_inputs = s.cin / s.parts;
  const std::size_t owners = side / s.pairs;  // invocations of a point and of a part
  const std::size_t each = s.floats ? 2 : 4;  // pairs of values in sixteen bytes
  std::vector<float> values(shares * std::size_t{s.held()} * s.lanes() * 2);
  const auto tap = [&](std::size_t o, std::size_t i, std::size_t y, std::size_t x) {
    return static_cast<double>(w.value.f[(((o * s.cin) + i) * 9) + (y * 3) + x]);
  };
  for (std::size_t o = 0; o < s.cout; ++o) {
    const std::size_t pair = o / 2 % side;
    for (std::size_t i = 0; i < s.cin; ++i) {
      std::array<std::array<double, kRowPoints>, 3> rows{};
      for (std::size_t y = 0; y < 3; ++y)
        rows[y] = along_rows(tap(o, i, y, 0), tap(o, i, y, 1), tap(o, i, y, 2));
      const std::size_t held = (i % part_inputs * s.pairs) + (pair % s.pairs);
      for (std::size_t x = 0; x < kRowPoints; ++x) {
        const std::array<double, kColumnPoints> both = along_columns(rows[0][x], rows[1][x], rows[2][x]);
        for (std::size_t y = 0; y < kColumnPoints; ++y) {
          const std::size_t spot = (((y * kRowPoints) + x) * s.parts) + (i / part_inputs);
          const std::size_t lane = (spot * owners) + (pair / s.pairs);
          const std::size_t four =
              (((o / (2 * side) * (s.held() / each)) + (held / each)) * s.lanes()) + lane;
          values[(((four * each) + (held % each)) * 2) + (o % 2)] = static_cast<float>(both[y]);
        }
      }
    }
  }
  std::vector<std::uint16_t> halves;
  if (!s.floats) std::ranges::transform(values, std::back_inserter(halves), kernels::ref::float_to_half);
  const auto bytes = s.floats ? std::as_bytes(std::span(values)) : std::as_bytes(std::span(halves));
  return {bytes.begin(), bytes.end()};
}

}  // namespace detail

// --- Lowering ---

std::expected<void, Refusal> Lowerer::conv_held_wino(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  if ((choice.tuning.size() != 6 && choice.tuning.size() != 7) || !detail::held_wino_suits(graph_, n))
    return detail::refuse_node(RefusalCode::InputMismatch, n, "held_wino does not suit it");
  const auto& attrs = std::get<lower::ConvAttrs>(n.attrs);
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const Desc4 yc = detail::result_desc(y->desc, attrs.epilogue);
  const auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  const detail::HeldWinoShape s{.cin = x->desc.c,
                                .cout = yc.c,
                                .outs = choice.tuning[0],
                                .parts = choice.tuning[1],
                                .across = choice.tuning[2],
                                .pairs = choice.tuning[3],
                                .run = choice.tuning[4],
                                .floats = choice.variant == detail::kHeldWinoFloats,
                                .slots = choice.tuning.size() == 7 ? choice.tuning[6] : 2};
  const std::uint32_t groups = choice.tuning[5];
  if (!s.whole() || groups == 0)
    return detail::refuse_node(RefusalCode::InputMismatch, n, "held_wino tuning");
  detail::ConvConstants e;
  const auto residual = conv_residual(n, attrs.epilogue, e);
  if (!residual) return std::unexpected(residual.error());
  const bool same =
      e.residual == 1 && n.inputs[lower::kConvResidual] == n.inputs[lower::kConvX] && s.cin == s.cout;
  if (e.residual > 1 || (e.residual == 1 && !same && (e.tr != 1 || e.lr != 1)))
    return detail::refuse_node(RefusalCode::InputMismatch, n, "held_wino: residual");
  std::vector<std::uint32_t> constants = detail::conv_constants(x->desc, x->type, yc, y->type, *win, 1, e);
  constants.insert(constants.end(), {s.outs, s.lanes(), s.parts, s.across, same ? 1U : 0U, s.pairs, s.run,
                                     target_.nvidia_tiles ? 1U : 0U,
                                     static_cast<std::uint32_t>(attrs.epilogue.space), s.slots});
  const Binding w{.kind = BindingKind::Blob,
                  .index = add_blob(detail::held_wino_weights(*constant_input(graph_, n, lower::kConvW), s))};
  const Binding b{.kind = BindingKind::Blob,
                  .index = add_blob(channel_floats(constant_input(graph_, n, lower::kConvB), s.cout))};
  emit(index, s.floats ? "net_conv_held_wino_f16" : "net_conv_held_wino_f16p", std::move(constants),
       {x->binding, w, b, *residual, y->binding}, {}, {groups, 1, 1});
  program_.dispatches.back().by_address = true;
  return {};
}

}  // namespace kirari::gpu::vk::net
