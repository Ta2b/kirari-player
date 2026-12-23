// ArtCNN wrapped in RGB by tools/upscale/wrap_luma_rgb.py, read for the native kernels of the CUDA backend
// (nets/artcnn): the input's luma Y' (1 × 1 Conv of R'G'B'), the ArtCNN network (a 3 × 3 Conv to C channels,
// four 3 × 3 Convs each followed by a Relu, a Conv whose output receives the first one's, a Conv to 4
// channels, ×2 DCR DepthToSpace, Clip), the color R'G'B' − Y' upscaled by half-pixel bilinear then added to
// the upscaled luma, clamped to [0, 1]. Any other graph is refused.
#pragma once

#include <array>
#include <cstddef>
#include <expected>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/types.h"
#include "onnx/rife_native.h"

namespace kirari::onnx {

// The file the player passes to the backend instead of the ONNX for native ArtCNN (engines/span_variants.h,
// native_variant): a copy of the ONNX, with this extension.
inline constexpr std::string_view kArtcnnNativeExtension = ".artcnn";

struct ArtcnnNative {
  static constexpr int kLayers = 7;
  int channels = 0;             // C: 32 for C4F32, 16 for C4F16
  std::array<float, 3> luma{};  // weights of R', G', B' in Y'
  // Seven 3 × 3 Convs with stride 1, edge 1: 1 → C; four C → C each followed by a Relu (zero slope); C → C,
  // to which the first one's output is added; C → 4 (the four phases of the DCR DepthToSpace).
  std::vector<RifeNativeLayer> layers;
  float low = 0.F, high = 1.F;  // Clip of the upscaled luma
  std::string input, output;    // ONNX names of the input and of the output
};

// Refused: ModelUnreadable (unreadable ONNX), ModelMismatch (another graph, with the node that stops it).
std::expected<ArtcnnNative, Refusal> artcnn_native(std::span<const std::byte> onnx);

// The same computation in f32 on the CPU, the reference for the check at load time: rgb in three height ×
// width planes, returns three 2·height × 2·width planes (before the output's FP16 rounding).
std::vector<float> artcnn_forward(const ArtcnnNative& net, std::span<const float> rgb, int height, int width);

}  // namespace kirari::onnx
