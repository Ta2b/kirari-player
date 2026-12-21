// The weight layout of the native convolution kernels: an ONNX Conv weight [cout][cin][k][k] (ConvTranspose:
// [cin][cout][k][k]) reordered as [cout][k²][cin], the layout every CUDA layer reads. The one copy of this
// permutation for the weight readers of onnx/ (RIFE, GMFSS, GMFlow, ArtCNN, the GMFSS pair) and of the SPAN
// package (gpu/span_fp8/onnx_weights.cpp).
#pragma once

#include <span>
#include <vector>

namespace kirari::onnx {

// from holds cout × cin × taps values; anything else gives an empty vector, which the readers refuse.
std::vector<float> conv_weights_tap_major(std::span<const float> from, int cout, int cin, int taps,
                                          bool transposed = false);

}  // namespace kirari::onnx
