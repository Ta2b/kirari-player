// The description of a native convolution layer, as onnx reads it: a light header, without device code, also
// read by the host C++.
#pragma once

#include <cstddef>
#include <vector>

namespace kirari::gpu::cuda {

// A layer, as onnx::RifeNativeLayer reads it: the weights, [cout][kernel²][cin]; or, of a separable one,
// those of each channel, depth, [cin][9], and those between the channels, [cout][cin].
struct RifeNativeConv {
  bool transposed = false;
  int cin = 0;
  int cout = 0;
  int stride = 1;
  std::vector<float> weights;
  std::vector<float> depth;  // empty: not separable
  std::vector<float> bias;
  std::vector<float> slope;  // empty: no activation
  std::vector<float> scale;  // empty: no residual
};

// The layers of a part of a network (an encoder, a block), in the order they run.
using RifeNativePiece = std::vector<RifeNativeConv>;

// What a tensor has between its images: pixels from the end of a row to the start of the next one, rows from
// the end of an image to the start of the next one.
struct Gaps {
  int pixels = 0, rows = 0;
};

// The bytes that the kernels that go down strips (separable.h, plain.h) may read before the first image of a
// tensor and after the last one, whatever they hold.
inline constexpr std::size_t kReadAround = 4096;

}  // namespace kirari::gpu::cuda
