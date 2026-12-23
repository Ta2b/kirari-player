// The description of a native convolution layer, as onnx reads it: a light header, without device code, also
// read by the host C++.
#pragma once

#include <vector>

namespace kirari::gpu::cuda {

// A layer, as onnx::RifeNativeLayer reads it (weights [cout][kernel²][cin] in floats).
struct RifeNativeConv {
  bool transposed = false;
  int cin = 0;
  int cout = 0;
  int stride = 1;
  std::vector<float> weights;
  std::vector<float> bias;
  std::vector<float> slope;  // empty: no activation
  std::vector<float> scale;  // empty: no residual
};

// The layers of a part of a network (an encoder, a block), in the order they run.
using RifeNativePiece = std::vector<RifeNativeConv>;

}  // namespace kirari::gpu::cuda
