// The GridNet of GMFSS Fortuna Union's fusion, as the native kernels do it (docs/engines.md): tensors at four
// sizes and a list of convolutions linking them, read in the fusion's ONNX by onnx/gmfss_native.h. Header
// without std::expected: nvcc reads it in C++20.
#pragma once

#include <vector>

namespace kirari::onnx {

// A 3 × 3 convolution with edge 1 (stride 1 or 2), or a stride-2 4 × 4 transposed one. Weights
// [cout][k²][cin] (k = 3, or 4 for the transposed one, whose ONNX weight [cin][cout][ky][kx] is stored the
// same way).
struct GmfssGridConv {
  bool transposed = false;
  int cin = 0;
  int cout = 0;
  int stride = 1;
  std::vector<float> weights;
  std::vector<float> bias;
  float in_slope = 1.0F;   // PReLU of the input, applied at read time (1: none)
  float out_slope = 1.0F;  // PReLU of the output, after the residual addition (1: none)
};

// A tensor of the network, stored per pixel (NHWC FP16): level 0 at the fusion's size h × w (half of the
// padded planes), 1 and 2 at half and a quarter, kGmfssFullLevel at double (the output).
inline constexpr int kGmfssFullLevel = -1;
struct GmfssGridTensor {
  int level = 0;
  int channels = 0;  // channels per pixel, a multiple of 8
};

// A convolution of the network: it reads from, adds skip (-1: nothing) and writes to. shuffle: the 64 → 256
// convolution followed by the tail's PixelShuffle(2), written by phases at double the size (channel c · 4 +
// phase of the convolution is channel c of the phase).
struct GmfssGridStep {
  GmfssGridConv conv;
  int from = 0;
  int skip = -1;
  int to = 0;
  bool shuffle = false;
};

// The inputs: x0 (16 channels: the three planes of warped0_1, those of RIFE's image, those of warped1_1, then
// seven zeros), x1 (the 64 features of warped0_1 then of warped1_1), x2 (warped0_2 then warped1_2), x3
// (warped0_3 then warped1_3); the output: the last tensor, 8 channels at double the size whose first three
// are the image, to be clamped to [0, 1].
inline constexpr int kGmfssGridInputs = 4;
inline constexpr int kGmfssFeatureChannels = 64;  // the features of warped*_1, after its 3 planes
struct GmfssGrid {
  std::vector<GmfssGridTensor> tensors;
  std::vector<GmfssGridStep> steps;
};

// The pieces of the GridNet, whose sums the load-time check chooses separately (docs/engines.md): rows 0, 1
// and 2 (the level of the tensor the convolution writes), then the tail, from the convolution that feeds the
// PixelShuffle to the end. The cut only reads the plan's structure, no name from the export.
inline constexpr int kGmfssQueuePiece = 3;
inline constexpr int kGmfssGridPieces = 4;
// The piece of each convolution; empty if the network does not have this shape (no PixelShuffle, nothing
// before it, or a convolution outside the three rows before the tail).
std::vector<int> gmfss_grid_pieces(const GmfssGrid& grid);

}  // namespace kirari::onnx
