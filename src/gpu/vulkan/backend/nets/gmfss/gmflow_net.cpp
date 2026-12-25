#include "gpu/vulkan/backend/nets/gmfss/gmflow_net.h"

#include <utility>

#include "gpu/vulkan/compute/refuse.h"
#include "onnx/gmflow_attention_native.h"
#include "onnx/gmflow_mlp.h"
#include "onnx/gmflow_propagation.h"

namespace kirari::gpu::vk {

std::expected<GmflowNet, Refusal> read_gmflow(const onnx::OnnxView& pair) {
  auto attention = onnx::gmflow_attention(pair);
  if (!attention) return std::unexpected(std::move(attention.error()));
  auto mlp = onnx::gmflow_mlp(pair);
  if (!mlp) return std::unexpected(std::move(mlp.error()));
  auto propagation = onnx::gmflow_propagation(pair);
  if (!propagation) return std::unexpected(std::move(propagation.error()));
  return GmflowNet{
      .attention = std::move(*attention), .mlp = std::move(*mlp), .propagation = std::move(*propagation)};
}

std::expected<GmflowScales, Refusal> gmflow_scales(const GmflowNet& net, int height, int width) {
  const std::array<int, 2>& splits = net.attention.splits;
  const GmflowScales scales{
      GmflowScale{.height = height / 8, .width = width / 8, .splits = splits[kEighth], .images = 2},
      GmflowScale{.height = height / 4, .width = width / 4, .splits = splits[kQuarter], .images = 4}};
  for (const GmflowScale& s : scales) {
    if (s.splits < 1 || s.height < s.splits || s.width < s.splits || s.height % s.splits != 0 ||
        s.width % s.splits != 0)
      return refuse(RefusalCode::ShapeInvalid, "GMFlow: tokens that do not cut into equal windows");
  }
  return scales;
}

}  // namespace kirari::gpu::vk
