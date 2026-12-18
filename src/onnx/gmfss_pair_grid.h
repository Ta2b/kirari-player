// The FeatureNet and the MetricNet of GMFSS Fortuna Union's pair as the native kernels do them
// (docs/engines.md): two small networks with the GridNet's types (gmfss_grid.h), read in the pair's ONNX by
// onnx/gmfss_pair_native.h. GMFlow and what prepares the MetricNet's input (backwarp, distances, flow
// consistency) form the "flow" (onnx/gmfss_pair_split.h), native as well (nets/gmflow). Header without
// std::expected: nvcc reads it in C++20.
#pragma once

#include "onnx/gmfss_grid.h"

namespace kirari::onnx {

// FeatureNet, for one image: tensor 0 is the image, three FP16 planes at double the fusion's size
// (kGmfssFullLevel), read as 16 channels of which 13 are zero; 1 to 3 are its outputs, feature_1 (64 channels
// at the fusion's size), source_2 (128, at half) and source_3 (192, at a quarter); the following ones, the
// outputs of the blocks' first convolutions.
inline constexpr int kGmfssFeatureImage = 0;
inline constexpr int kGmfssFeatureLevels = 3;  // the outputs: tensors 1 to 3, levels 0 to 2

// MetricNet: tensor 0 is the input of metric_in, its 14 planes (half0, half1, -metric0, -metric1, the two
// normalized flows, the two occlusions) stored as 16 channels per pixel; 1, the output of metric_out before
// tanh × 10, 2 useful channels out of 8 (the metric of each side); the following ones, the network's sums.
inline constexpr int kGmfssMetricInput = 0;
inline constexpr int kGmfssMetricOutput = 1;
inline constexpr int kGmfssMetricPlanes = 14;
inline constexpr float kGmfssMetricScale = 10.F;  // the output: tanh(x) × 10

struct GmfssPairNets {
  GmfssGrid features;
  GmfssGrid metric;
};

}  // namespace kirari::onnx
