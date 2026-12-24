// The weights of a piece of fused RIFE (rife_split.h: the encoder or a block) read for the native kernels of
// the CUDA backend (docs/engines.md: a piece these kernels refuse sends the chain to Vulkan). A piece is a
// chain of convolutions: from its single input to its single output, 3 × 3 Convs (stride 1 or 2, edge 1)
// followed or not by an activation (LeakyRelu, PRelu, Relu), a per-channel scale (Mul) and a residual
// addition of the convolution's input (Add), then a stride-2 4 × 4 ConvTranspose at the end. This is
// RIFE 4.2x's encoder (cnn0 to cnn3) and its IFBlock (conv0, convblock of ResConv with beta, lastconv). For
// TemporalFix (docs/temporalfix.md), without a transposed one: a per-channel Conv (groups = channels) and the
// 1 × 1 Conv that directly follows it make one separable layer. Everything else is refused.
#pragma once

#include <cstddef>
#include <expected>
#include <span>
#include <vector>

#include "core/types.h"

namespace kirari::onnx {

struct RifeNativeLayer {
  bool transposed = false;  // stride-2 4 × 4 ConvTranspose, edge 1; otherwise 3 × 3 Conv, edge 1 (or folded)
  int cin = 0;
  int cout = 0;
  int kernel = 3;  // 3, or 4 for the transposed one
  int stride = 1;  // 1 or 2 (2 for the transposed one)
  // [cout][kernel × kernel][cin], in floats (the model's FP16 values, exact). Transposed: the ONNX weight
  // [cin][cout][ky][kx] stored the same way, [cout][ky × 4 + kx][cin].
  // Separable: [cout][cin], those of the 1 × 1.
  std::vector<float> weights;
  std::vector<float> depth;  // separable: the 3 × 3 of each channel, [cin][9], before the 1 × 1; or empty
  std::vector<float> bias;   // cout values (zeros if the convolution has none); separable: of both
  std::vector<float> slope;  // negative slope of the activation per channel; empty: no activation
  // Residual: output = act(scale · (conv + bias) + the convolution's input); empty: no residual.
  std::vector<float> scale;
};

// The piece's layers, in order. Refused: ModelUnreadable (unreadable ONNX), ModelMismatch (structure other
// than a recognized chain of convolutions, with the node that stops it).
std::expected<std::vector<RifeNativeLayer>, Refusal> rife_native_layers(std::span<const std::byte> piece);

// Do the layers form what the kernels can do? One or more 3 × 3 convolutions (the first with in_channels
// channels), none of them separable, then a single transposed one with out_channels channels, without
// activation or residual; each layer reads the previous one's channels, a residual keeps its channels.
// ModelMismatch refusal.
std::expected<void, Refusal> rife_native_check(std::span<const RifeNativeLayer> layers, int in_channels,
                                               int out_channels);

// The same check for a TemporalFix piece (tfix_split.h): 3 × 3 convolutions only, the first with in_channels
// channels, the last with out_channels; each layer reads the previous one's channels, a residual keeps its
// channels. ModelMismatch refusal.
std::expected<void, Refusal> conv_chain_check(std::span<const RifeNativeLayer> layers, int in_channels,
                                              int out_channels);

}  // namespace kirari::onnx
