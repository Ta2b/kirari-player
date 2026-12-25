// The depthwise_run variant of a depthwise Conv; the contract is in conv_depthwise.h.
#include "gpu/vulkan/backend/net/conv_depthwise.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <string>
#include <utility>
#include <variant>

#include "gpu/vulkan/backend/net/conv_separable.h"
#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "lower/graph.h"

namespace kirari::gpu::vk::net {
namespace detail {

namespace {

constexpr std::uint32_t kRows = 2;  // output rows of an invocation (net_conv_depthwise_f16.comp, ROWS)
constexpr std::uint32_t kTaps = 9;

// The weights then the biases of each quad of channels, zeros beyond the last one.
std::vector<std::byte> depthwise_blob(const lower::Tensor& w, const lower::Tensor* bias,
                                      std::uint32_t channels) {
  constexpr std::size_t kPlaces = kTaps + 1;
  std::vector<float> out(std::size_t{div_up(channels, 4U)} * kPlaces * 4, 0.0F);
  for (std::size_t c = 0; c < channels; ++c) {
    for (std::size_t t = 0; t < kPlaces; ++t) {
      const float v = t < kTaps ? w.value.f[(c * kTaps) + t] : (bias != nullptr ? bias->value.f[c] : 0.0F);
      out[(((c / 4 * kPlaces) + t) * 4) + (c % 4)] = v;
    }
  }
  std::vector<std::byte> bytes(out.size() * sizeof(float));
  std::memcpy(bytes.data(), out.data(), bytes.size());
  return bytes;
}

}  // namespace

bool depthwise_run_suits(const lower::Graph& graph, const lower::Node& node, const Target& target) {
  const auto* attrs = std::get_if<lower::ConvAttrs>(&node.attrs);
  if (node.op != lower::OpKind::Conv || attrs == nullptr || !target.f16_storage ||
      constant_input(graph, node, lower::kConvW) == nullptr)
    return false;
  const lower::Epilogue& e = attrs->epilogue;
  if (e.gate || e.space > 1 || e.act == lower::Activation::PRelu) return false;
  const auto half_pixels = [](const lower::Tensor& t) {
    return t.known && t.type == lower::DataType::F16 && t.layout == lower::Layout::Nhwc16 &&
           t.dims.size() == 4;
  };
  const lower::Tensor& x = graph.tensors[node.inputs[lower::kConvX]];
  const lower::Tensor& y = graph.tensors[node.outputs[0]];
  if (!half_pixels(x) || !half_pixels(y) || x.dims[1] != attrs->group || y.dims[1] != attrs->group)
    return false;
  if (e.residual && !half_pixels(graph.tensors[node.inputs[lower::kConvResidual]])) return false;
  const auto win = conv_window(graph, node);
  return win && win->kh == 3 && win->kw == 3 && win->sh == 1 && win->sw == 1 && win->dh == 1 && win->dw == 1;
}

void add_depthwise_run_candidates(const lower::Graph& graph, const lower::Node& node, const Target& target,
                                  std::vector<KernelChoice>& out) {
  if (!depthwise_run_suits(graph, node, target)) return;
  for (const std::uint32_t run : {8U, 16U, 4U})
    out.push_back({.variant = std::string(kDepthwiseRun), .tuning = {run, 64}});
}

}  // namespace detail

std::expected<void, Refusal> Lowerer::conv_depthwise(std::size_t index, const KernelChoice& choice) {
  const lower::Node& n = graph_.nodes[index];
  if (choice.tuning.size() != 2 || choice.tuning[0] < 1 || choice.tuning[0] > 32 || choice.tuning[1] < 1 ||
      choice.tuning[1] > target_.max_workgroup_invocations)
    return detail::refuse_node(RefusalCode::InputMismatch, n, "incomplete depthwise_run tuning");
  if (!detail::depthwise_run_suits(graph_, n, target_))
    return detail::refuse_node(RefusalCode::FeatureUnavailable, n, "depthwise_run: 3 × 3 of stride 1 only");
  if (fuse_) {
    const auto end = detail::separable_end(graph_, index, target_, aliases_);
    if (end && detail::separable_sums(choices_[*end])) return conv_separable(index, *end);
  }
  const std::uint32_t run = choice.tuning[0];
  const std::uint32_t lanes = choice.tuning[1];
  const auto& attrs = std::get<lower::ConvAttrs>(n.attrs);
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  detail::ConvConstants e;
  const auto residual = conv_residual(n, attrs.epilogue, e);
  if (!residual) return std::unexpected(residual.error());
  // The runs of all the rows one after the other on x, the images on z.
  const std::uint32_t runs = detail::div_up(y->desc.w, run) * detail::div_up(y->desc.h, detail::kRows);
  const std::uint32_t across = detail::div_up(runs * detail::div_up(y->desc.c, 4U), lanes);
  if (across > target_.max_workgroup_count_x || x->desc.n > detail::kMaxGroups)
    return detail::refuse_node(RefusalCode::ShapeInvalid, n, "too many groups");
  std::vector<std::uint32_t> constants =
      detail::conv_constants(x->desc, x->type, y->desc, y->type, *win, y->desc.c, e);
  constants.push_back(run);
  constants.push_back(lanes);
  const Binding w{
      .kind = BindingKind::Blob,
      .index = add_blob(detail::depthwise_blob(*constant_input(graph_, n, lower::kConvW),
                                               constant_input(graph_, n, lower::kConvB), y->desc.c))};
  emit(index, "net_conv_depthwise_f16", std::move(constants), {x->binding, w, *residual, y->binding}, {},
       {across, 1, x->desc.n});
  return {};
}

}  // namespace kirari::gpu::vk::net
