// The layers of a piece of a network as the kernels take them (kernels/conv/layer.h), from those read in its
// model (onnx/rife_native.h).
#pragma once

#include <utility>
#include <vector>

#include "gpu/nvidia/kernels/conv/layer.h"
#include "onnx/rife_native.h"

namespace kirari::gpu::cuda {

inline RifeNativePiece native_piece(std::vector<onnx::RifeNativeLayer> layers) {
  RifeNativePiece piece;
  piece.reserve(layers.size());
  for (onnx::RifeNativeLayer& layer : layers) {
    piece.push_back({.transposed = layer.transposed,
                     .cin = layer.cin,
                     .cout = layer.cout,
                     .stride = layer.stride,
                     .weights = std::move(layer.weights),
                     .depth = std::move(layer.depth),
                     .bias = std::move(layer.bias),
                     .slope = std::move(layer.slope),
                     .scale = std::move(layer.scale)});
  }
  return piece;
}

}  // namespace kirari::gpu::cuda
