// What the Vulkan kernels of GMFlow (arXiv 2111.13680) take from GMFSS's pair: the weights of its transformer
// and of its propagation, and the sizes of its tokens.
#pragma once

#include <array>
#include <cstddef>
#include <expected>

#include "core/types.h"
#include "onnx/gmflow_attention.h"
#include "onnx/gmflow_mlp_plan.h"
#include "onnx/gmflow_onnx_view.h"
#include "onnx/gmflow_propagation_plan.h"

namespace kirari::gpu::vk {

struct GmflowNet {
  onnx::GmflowAttention attention;
  onnx::GmflowMlp mlp;
  onnx::GmflowPropagation propagation;
};
// Refused: ModelMismatch (a structure that the kernels do not redo).
std::expected<GmflowNet, Refusal> read_gmflow(const onnx::OnnxView& pair);

// The tokens of a scale: images side by side, each cut into splits × splits windows.
struct GmflowScale {
  int height = 0;
  int width = 0;
  int splits = 0;
  int images = 0;
  constexpr int plane() const { return height * width; }
};
inline constexpr std::size_t kEighth = 0;
inline constexpr std::size_t kQuarter = 1;
using GmflowScales = std::array<GmflowScale, 2>;

// Those of a height × width fusion: both images at an eighth; at a quarter, these then each brought onto the
// other. Refused: ShapeInvalid (tokens that do not cut into equal windows).
std::expected<GmflowScales, Refusal> gmflow_scales(const GmflowNet& net, int height, int width);

}  // namespace kirari::gpu::vk
