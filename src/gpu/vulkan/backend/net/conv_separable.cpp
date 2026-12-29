// A separable layer in one launch; the contract is in conv_separable.h.
#include "gpu/vulkan/backend/net/conv_separable.h"

#include <cstdlib>
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <variant>
#include <vector>

#include "gpu/vulkan/backend/device/matrix_lanes.h"
#include "gpu/vulkan/backend/net/conv_depthwise.h"
#include "gpu/vulkan/backend/net/conv_resident.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/matrix_form.h"
#include "gpu/vulkan/backend/net/params.h"
#include "kernels/ref/half.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace detail {
namespace {

constexpr std::uint32_t kSide = 16;  // of a matrix: points of a strip, channels of a tile
constexpr std::int64_t kMostChannels = 64;
constexpr std::size_t kTaps = 9;

std::vector<std::byte> halves(std::span<const float> values) {
  std::vector<std::uint16_t> out(values.size());
  kernels::ref::floats_to_halves(values, out);
  std::vector<std::byte> bytes(out.size() * sizeof(std::uint16_t));
  std::memcpy(bytes.data(), out.data(), bytes.size());
  return bytes;
}

// For the columns of RADV: [sixteen outputs][sixteen inputs], tiles by rows.
std::vector<std::byte> tiles_by_rows(const lower::Tensor& w, std::size_t channels) {
  std::vector<float> out(channels * channels);
  std::size_t to = 0;
  for (std::size_t of = 0; of < channels; of += kSide)
    for (std::size_t in = 0; in < channels; in += kSide)
      for (std::size_t row = 0; row < kSide; ++row)
        for (std::size_t column = 0; column < kSide; ++column)
          out[to++] = w.value.f[((of + row) * channels) + in + column];
  return halves(out);
}

// The weights of the 1 × 1: [sixteen inputs][sixteen outputs], tiles in the order of the lanes.
std::vector<std::byte> tiles_of(const lower::Tensor& w, std::size_t channels) {
  std::vector<float> out(channels * channels);
  std::size_t to = 0;
  for (std::size_t in = 0; in < channels; in += kSide)
    for (std::size_t of = 0; of < channels; of += kSide)
      for (std::size_t lane = 0; lane < kMatrixLanes; ++lane)
        for (std::size_t e = 0; e < kLaneHalves; ++e) {
          const MatrixPlace at = place_in_b(lane, e);
          out[to++] = w.value.f[((of + channel_in_row(at.column)) * channels) + in + channel_in_row(at.row)];
        }
  return halves(out);
}

// The nine taps of the 3 × 3 then what the layer adds, by channel: the bias of the 3 × 3 goes through the
// 1 × 1 beforehand.
std::vector<std::byte> taps_of(const lower::Tensor& w3, const lower::Tensor* b3, const lower::Tensor& w1,
                               const lower::Tensor* b1, std::size_t channels) {
  std::vector<float> out((kTaps + 1) * channels);
  for (std::size_t c = 0; c < channels; ++c) {
    for (std::size_t t = 0; t < kTaps; ++t) out[(t * channels) + c] = w3.value.f[(c * kTaps) + t];
    double added = b1 != nullptr ? b1->value.f[c] : 0.0;
    if (b3 != nullptr)
      for (std::size_t in = 0; in < channels; ++in)
        added += static_cast<double>(w1.value.f[(c * channels) + in]) * b3->value.f[in];
    out[(kTaps * channels) + c] = static_cast<float>(added);
  }
  return halves(out);
}

// y = LeakyRelu(1 × 1(v) + b + x), the slope from 0 to 1: the shader takes a maximum.
bool ends_layer(const lower::Node& end, lower::TensorId v, lower::TensorId x) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&end.attrs);
  if (end.op != lower::OpKind::Conv || attrs == nullptr || attrs->group != 1) return false;
  const lower::Epilogue& e = attrs->epilogue;
  const bool leaky = e.act == lower::Activation::LeakyRelu && e.alpha >= 0.0F && e.alpha <= 1.0F;
  return leaky && attrs->in_slope == 1.0F && e.residual && !e.gate && e.space <= 1 &&
         end.inputs[lower::kConvX] == v && end.inputs[lower::kConvResidual] == x;
}

// For the kernel without matrices: [four registers][invocation of a team], an input for two outputs in each
// register.
std::vector<std::byte> registers_of(const lower::Tensor& w, std::size_t channels) {
  const std::size_t team = channels / 2;
  std::vector<float> out(channels * channels);
  for (std::size_t o = 0; o < channels; ++o)
    for (std::size_t in = 0; in < channels; ++in)
      out[((((in / 4 * team) + (o / 2)) * 4 + (in % 4)) * 2) + (o % 2)] = w.value.f[(o * channels) + in];
  return halves(out);
}

}  // namespace

bool held_separable(const Target& target) {
  constexpr std::uint32_t kLanes = 128;  // four teams of 64 channels
  constexpr std::uint32_t kShared = 2 * 16 * 9 * 16;
  return !target.matrix_units && target.resident && (target.nvidia_tiles || std::getenv("KIRARI_AB_HELD") != nullptr) &&
         target.max_workgroup_invocations >= kLanes && target.max_shared_memory >= kShared;
}

bool separable_layers(const Target& target) {
  return target.matrix_lanes || (target.matrix_wino && target.matrix_columns_held) || held_separable(target);
}

std::optional<std::size_t> separable_end(const lower::Graph& graph, std::size_t node, const Target& target,
                                         std::span<const lower::Alias> aliases) {
  const lower::Node& n = graph.nodes[node];
  if (!depthwise_run_suits(graph, n, target)) return std::nullopt;
  const lower::TensorId x = n.inputs[lower::kConvX];
  const lower::TensorId v = n.outputs[0];
  const lower::Dims& dims = graph.tensors[x].dims;
  const std::int64_t channels = dims[1];
  const auto& attrs = std::get<lower::ConvAttrs>(n.attrs);
  const lower::Epilogue& e = attrs.epilogue;
  if (!separable_layers(target) || attrs.in_slope != 1.0F || e.residual || e.act != lower::Activation::None ||
      channels % kSide != 0 || channels > kMostChannels || graph.tensors[v].dims != dims ||
      !unseen(graph, v, aliases))
    return std::nullopt;
  const std::optional<std::size_t> end = sole_reader(graph, node, v);
  if (!end || !ends_layer(graph.nodes[*end], v, x)) return std::nullopt;
  const lower::Tensor& y = graph.tensors[graph.nodes[*end].outputs[0]];
  const lower::Tensor* w = constant_input(graph, graph.nodes[*end], lower::kConvW);
  const auto around = conv_window(graph, n);
  if (w == nullptr || w->dims != lower::Dims{channels, channels, 1, 1} || !around || around->pt != 1 ||
      around->pl != 1 || y.dims != dims || y.type != lower::DataType::F16 ||
      y.layout != lower::Layout::Nhwc16)
    return std::nullopt;
  return end;
}

bool separable_sums(const KernelChoice& end) {
  return end.variant == kResidentPacked ||
         ((end.variant.starts_with("coopmat") || end.variant.starts_with("matrix")) &&
          end.variant.ends_with("_acc16"));
}

void end_separable_layers(const lower::Graph& graph, const Target& target,
                          std::span<const std::vector<KernelChoice>> options,
                          std::span<KernelChoice> choices) {
  for (std::size_t k = 0; k < graph.nodes.size(); ++k) {
    const std::optional<std::size_t> end = separable_end(graph, k, target, {});
    if (!end || separable_sums(choices[*end])) continue;
    const auto sums = std::ranges::find_if(options[*end], separable_sums);
    if (sums != options[*end].end()) choices[*end] = *sums;
  }
}

}  // namespace detail

std::expected<void, Refusal> Lowerer::conv_separable(std::size_t index, std::size_t end) {
  const lower::Node& n = graph_.nodes[index];
  const lower::Node& last = graph_.nodes[end];
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(last.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const Desc4& d = x->desc;
  const lower::Tensor& w1 = *constant_input(graph_, last, lower::kConvW);
  const bool held = detail::held_separable(target_);
  const bool columns = !held && !target_.matrix_lanes;
  const Binding tiles{.kind = BindingKind::Blob,
                      .index = add_blob(held      ? detail::registers_of(w1, d.c)
                                        : columns ? detail::tiles_by_rows(w1, d.c)
                                                  : detail::tiles_of(w1, d.c))};
  const Binding taps{.kind = BindingKind::Blob,
                     .index = add_blob(detail::taps_of(*constant_input(graph_, n, lower::kConvW),
                                                       constant_input(graph_, n, lower::kConvB), w1,
                                                       constant_input(graph_, last, lower::kConvB), d.c))};
  // Each group takes a share of the strips: eight of a subgroup for each compute unit, or four of several.
  constexpr std::uint32_t kUnits = 32;  // of a card that does not say
  const std::uint32_t units = target_.compute_units == 0 ? kUnits : target_.compute_units;
  const std::uint32_t groups = std::min(units * (held ? 4 : 8), target_.max_workgroup_count_x);
  const float slope = std::get<lower::ConvAttrs>(last.attrs).epilogue.alpha;
  if (held) {
    emit(index, "net_conv_held_separable_f16p", {d.c, target_.nvidia_tiles ? 1U : 0U, 2 * d.c},
         {x->binding, tiles, taps, y->binding}, {d.n, d.h, d.w, std::bit_cast<std::uint32_t>(slope)},
         {groups, 1, 1});
    program_.dispatches.back().by_address = true;
    absorb(index, std::array{end});
    return {};
  }
  const MatrixForm form = target_.matrix_units ? matrix_form(target_) : MatrixForm::Emulated;
  emit(index, matrix_shader(columns ? "net_conv_separable_columns" : "net_conv_separable_f16", form), {d.c},
       {x->binding, tiles, taps, y->binding}, {d.n, d.h, d.w, std::bit_cast<std::uint32_t>(slope)},
       {groups, 1, 1});
  program_.dispatches.back().subgroup = matrix_form_subgroup(form);
  program_.dispatches.back().by_address = !columns;
  absorb(index, std::array{end});
  return {};
}

}  // namespace kirari::gpu::vk::net
