// CPU reference, in double, of what links the convolutions of fused TemporalFix (spec/tfix_fused.h): each
// operator of the ONNX graph (blur, Resize, GridSample, Concat, sigmoid, blend) is applied one after the
// other. No fp16 rounding. Tests: tests/unit/kernels/tfix_fused_test.cpp; the CUDA kernels are compared
// against it (tests/unit/backend_cuda/tfix_kernels_test.cpp).
#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "kernels/spec/tfix_fused.h"

namespace kirari::kernels::ref {

// What a window reads, by planes: the seven images at the network's size, their features at the same size
// (the encoder's output), and the outputs Y_b of the blocks already computed, support after support.
struct TfixFusedState {
  int height = 0;
  int width = 0;
  std::array<std::vector<double>, kTfixFrames> images;
  std::array<std::vector<double>, kTfixFrames> traits;
  std::vector<std::vector<double>> y;
};

// The seven planes of a frame at a level, its image then its features: blurred, then reduced.
std::vector<double> tfix_fused_pyramid(const TfixFusedState& state, int frame, int level);

// Input X_b of block b, support after support: y[0..b-1] must be there.
std::vector<double> tfix_fused_block_input(const TfixFusedState& state, int b);

// The input of the confidence head, support after support, and what is added to its output, the mask of the
// last block reduced like the images: the three blocks must be there.
struct TfixFusedConfidence {
  std::vector<double> input;
  std::vector<double> mask;
};
TfixFusedConfidence tfix_fused_confidence(const TfixFusedState& state);

// The stabilized image, at the network's size, from the confidence of each support at level 2: the output of
// the head with the mask added.
std::vector<double> tfix_fused_image(const TfixFusedState& state, const std::vector<double>& confidence);

// At half size, an image twice larger that takes what the network changed in its reduction by two.
std::vector<double> tfix_fused_carried(const std::vector<double>& image, const std::vector<double>& reduced,
                                       const std::vector<double>& stabilized, int height, int width);

}  // namespace kirari::kernels::ref
