// The end of a block of SPAN in one dispatch; the contract is in relay_end.h.
#include "gpu/vulkan/backend/net/relay_end.h"

#include <algorithm>
#include <format>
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

constexpr std::uint32_t kGateChannels = 48;

// The channel of the tensor that the products of the 1 × 1 have at the rank at of a sixteen, input or output:
// a lane holds four neighbours of each sixteen, and has a quarter of the channels one after the other.
std::uint32_t gate_channel(std::uint32_t channels, std::uint32_t sixteen, std::uint32_t at) {
  const std::uint32_t share = at % 8 / 2;
  return (4 * ((share * channels / kMatrixSide) + sixteen)) + (at % 2) + (2 * (at / 8));
}

}  // namespace

std::optional<RelayEnd> relay_end_layer(const lower::Graph& graph, lower::GraphIndex& nodes, std::size_t node,
                                        const Target& target) {
  // By eight inputs, a product of 16 × 16 pixels and channels would be two, and the weights as many matrices.
  if (target.matrix_by_eight) return std::nullopt;
  const lower::Node& end = graph.nodes[node];
  const auto size = block_end_layer(graph, end, target);
  if (!size || size->channels != kGateChannels || nodes.sole_reader(end.inputs[lower::kConvX]) != node)
    return std::nullopt;
  const std::size_t before = nodes.producer(end.inputs[lower::kConvX]);
  if (before == lower::kNoNode) return std::nullopt;
  const auto square = relay_layer(graph, graph.nodes[before], target);
  if (!square || square->planes || square->channels != size->channels ||
      std::get<lower::ConvAttrs>(graph.nodes[before].attrs).epilogue.act != lower::Activation::None)
    return std::nullopt;
  return RelayEnd{.size = *size, .before = before};
}

std::vector<std::byte> relay_end_weights(const lower::Tensor& square, const lower::Tensor& point) {
  std::vector<std::byte> out = relay_weights(square);
  const auto channels = static_cast<std::uint32_t>(point.dims[0]);
  const std::uint32_t sixteens = channels / kMatrixSide;
  std::vector<float> weights;
  weights.reserve(std::size_t{channels} * channels);
  for (std::uint32_t product = 0; product < sixteens * sixteens; ++product)
    for (std::uint32_t lane = 0; lane < kLanes; ++lane)
      for (std::uint32_t held = 0; held < 8; ++held) {
        // The matrix is the second operand: the lane has two of its columns, the outputs.
        const std::uint32_t output =
            gate_channel(channels, product % sixteens, (lane / 4) + (held / 4 * (kMatrixSide / 2)));
        const std::uint32_t input = gate_channel(
            channels, product / sixteens, (2 * (lane % 4)) + (held % 2) + (held / 2 % 2 * (kMatrixSide / 2)));
        weights.push_back(point.value.f[(std::size_t{output} * channels) + input]);
      }
  const std::vector<std::byte> packed = half_floats(weights);
  out.insert(out.end(), packed.begin(), packed.end());
  return out;
}

std::vector<std::byte> relay_end_bias(const lower::Tensor* square, const lower::Tensor* point,
                                      std::uint32_t channels) {
  std::vector<std::byte> out = relay_bias(square, channels);
  const std::vector<std::byte> packed = relay_bias(point, channels);
  out.insert(out.end(), packed.begin(), packed.end());
  return out;
}

}  // namespace detail

// --- Lowering ---

std::expected<void, Refusal> Lowerer::conv_relay_end(std::size_t index) {
  const lower::Node& end = graph_.nodes[index];
  lower::GraphIndex nodes(graph_);
  const auto layer = detail::relay_end_layer(graph_, nodes, index, target_);
  if (!layer || layer->before >= absorbed_.size() || !absorbed_[layer->before])
    return detail::refuse_node(RefusalCode::InputMismatch, end, "kernel of two nodes, lowered for one");
  const lower::Node& square = graph_.nodes[layer->before];
  const lower::TensorId from = square.inputs[lower::kConvX];
  const lower::TensorId residual = end.inputs[lower::kConvResidual];
  const auto x = bind(from);
  if (!x) return std::unexpected(x.error());
  const auto r = bind(residual);
  if (!r) return std::unexpected(r.error());
  const auto y = bind(end.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const auto blob = [&](std::vector<std::byte> bytes) {
    return Binding{.kind = BindingKind::Blob, .index = add_blob(std::move(bytes))};
  };
  const detail::RelayLayer& size = layer->size;
  const Binding weights = blob(detail::relay_end_weights(*constant_input(graph_, square, lower::kConvW),
                                                         *constant_input(graph_, end, lower::kConvW)));
  const Binding bias =
      blob(detail::relay_end_bias(constant_input(graph_, square, lower::kConvB),
                                  constant_input(graph_, end, lower::kConvB), size.channels));
  std::vector<Binding> bindings{x->binding, weights, bias, r->binding, y->binding};
  const MatrixForm form = detail::lane_form(target_);
  if (form == MatrixForm::Emulated) bindings.push_back(relay_scratch());
  BandDispatch band{.push = {.to = size.height,
                             .output = detail::whole_rows(y->desc),
                             .sources = {detail::whole_rows(x->desc), detail::whole_rows(r->desc)}},
                    .sources = {{{.tensor = from, .binding = 0, .radius = 1},
                                 {.tensor = residual, .binding = 3, .in_place = true}}},
                    .output = {.tensor = end.outputs[0], .binding = 4},
                    .unwritten = square.outputs[0],
                    .in_place_constant = 4,
                    .height = size.height,
                    .row_bytes = size.width * size.channels * 2};
  emit_band(index, matrix_shader(std::format("net_conv_relay_end_c{}", size.channels), form),
            {size.width, size.height, target_.compute_units, 0U, 0U}, std::move(bindings), band);
  program_.dispatches.back().by_address = form != MatrixForm::Emulated;
  return {};
}

}  // namespace kirari::gpu::vk::net
