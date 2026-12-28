// The outermost pixels of an image that a joined Conv enlarged, written again after it with weights of their
// own (lower::kConvRim, lower/pass_join.cpp): one dispatch, whichever kernel wrote the rest.
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <variant>
#include <vector>

#include "gpu/vulkan/backend/net/lower.h"
#include "gpu/vulkan/backend/net/lower_detail.h"
#include "gpu/vulkan/backend/net/params.h"
#include "lower/ir.h"

namespace kirari::gpu::vk::net {
namespace {

constexpr std::size_t kColours = 4;  // that the shader sums together

// [place][tap][colour] in float32, the colours that the image does not have at zero.
std::vector<std::byte> rim_weights(const lower::Tensor& rim) {
  const auto colours = static_cast<std::size_t>(rim.dims[1]), line = static_cast<std::size_t>(rim.dims[2]);
  const auto places = static_cast<std::size_t>(rim.dims[0]);
  std::vector<float> out(places * line * kColours);
  for (std::size_t place = 0; place < places; ++place)
    for (std::size_t c = 0; c < colours; ++c)
      for (std::size_t tap = 0; tap < line; ++tap)
        out[(place * line + tap) * kColours + c] = rim.value.f[(place * colours + c) * line + tap];
  const auto bytes = std::as_bytes(std::span(out));
  return {bytes.begin(), bytes.end()};
}

}  // namespace

std::expected<void, Refusal> Lowerer::conv_rim(std::size_t index) {
  const lower::Node& n = graph_.nodes[index];
  const lower::Tensor* rim = constant_input(graph_, n, lower::kConvRim);
  if (rim == nullptr) return {};
  auto x = bind(n.inputs[lower::kConvX]);
  if (!x) return std::unexpected(x.error());
  auto y = bind(n.outputs[0]);
  if (!y) return std::unexpected(y.error());
  const auto win = conv_window(graph_, n);
  if (!win) return std::unexpected(win.error());
  const lower::Epilogue& epilogue = std::get<lower::ConvAttrs>(n.attrs).epilogue;
  const Desc4& to = y->desc;
  if (to.c > kColours) return detail::refuse_node(RefusalCode::ShapeInvalid, n, "rim: four colours at most");
  detail::ConvConstants e;
  if (const auto residual = conv_residual(n, epilogue, e); !residual)
    return std::unexpected(residual.error());
  const std::array tensors{*x, *y};
  auto name = shader("net_conv_rim", tensors);
  if (!name) return std::unexpected(name.error());
  constexpr std::uint32_t kLanes = 64;
  std::vector<std::uint32_t> constants =
      detail::conv_constants(x->desc, x->type, detail::result_desc(to, epilogue), y->type, *win, 1, e);
  constants.insert(constants.end(), {0U, kLanes});
  const Binding weights{.kind = BindingKind::Blob, .index = add_blob(rim_weights(*rim))};
  emit(index, *std::move(name), std::move(constants), {x->binding, weights, y->binding}, {},
       {detail::div_up(2 * (to.h + to.w) - 4, kLanes), 1, to.n});
  return {};
}

}  // namespace kirari::gpu::vk::net
