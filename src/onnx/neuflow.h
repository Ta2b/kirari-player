// NeuFlow v2 as the native kernels do it (docs/cuda-kernels.md): the weights, read by their names in the
// pair's ONNX by onnx/neuflow_native.h. Header without std::expected: nvcc reads it in C++20. Reference:
// NeuFlow v2 (arXiv 2408.10161); its graph, tools/gmfss/neuflow_graph.py.
//
// The strided convolutions of large kernels (8 × 8 by 4, 6 × 6 by 2, 8 × 8 by 8) are read as 3 × 3 or 1 × 1
// of stride 1 over cells: the pixels that a step covers become channels, [row][column][channel] of the cell.
// The taps that the 3 × 3 reaches and the original does not are zero.
#pragma once

#include <array>
#include <vector>

#include "onnx/gmflow_backbone.h"
#include "onnx/gmfss_grid.h"

namespace kirari::onnx {

inline constexpr int kNeuflowFeatures = 128;  // of each scale, a sixteenth and an eighth of the images
inline constexpr int kNeuflowContext = 64;
inline constexpr int kNeuflowTokens = kNeuflowContext + kNeuflowFeatures;  // the context first
inline constexpr int kNeuflowRadius = 4;
inline constexpr int kNeuflowSide = 2 * kNeuflowRadius + 1;
inline constexpr int kNeuflowCorrelations = kNeuflowSide * kNeuflowSide;
inline constexpr int kNeuflowFactor = 8;      // of the upsampling
inline constexpr int kNeuflowIterations = 8;  // at an eighth; one at a sixteenth
inline constexpr float kNeuflowStateLimit = 4.F;
inline constexpr float kNeuflowSlope = 0.1F;  // of the LeakyReLU
// The cells: of the half image by 4, of the quarter by 2, of the eighth by 2 (at a sixteenth), of the image
// by 8, and of the eighth's features by 2 (at a sixteenth).
inline constexpr int kNeuflowCells4 = 3 * 16, kNeuflowCells2 = 3 * 4, kNeuflowCells8 = 3 * 64,
                     kNeuflowFold = 4 * kNeuflowTokens;

// Two 3 × 3 one after the other.
struct NeuflowPair {
  GmfssGridConv first, second;
};

// A layer of the cross attention. The query, the key and the value are one projection of 3 × 192 outputs; the
// gains and the offsets are those of its LayerNorms.
struct NeuflowAttention {
  GmflowConv projection, merge, widen, narrow;
  std::vector<float> message_gain, message_offset, gain, offset;
};

// What an iteration reads, by channel: the state (64), the correlations (81), the flow (2). Apart, what no
// iteration changes: the context (64), the radius.
struct NeuflowRefine {
  GmfssGridConv context;      // the context → 128, added to the first one's output before its LeakyReLU
  std::vector<float> radius;  // what the radius, a constant plane, adds to the same: [128][tap]
  GmfssGridConv first;        // [state, correlations, flow] → 128
  std::vector<GmfssGridConv> inner;  // the six after it
  GmfssGridConv last;                // → the next state (64), the correction of the flow (2)
};
inline constexpr int kNeuflowMoving = kNeuflowContext + kNeuflowCorrelations + 2;

struct NeuflowWeights {
  // The backbone, at an eighth: cells by 4 → 256, cells by 2 → 128, then both → 192. The first of a
  // concatenation's convolution is cut by input: without bias, then with it.
  NeuflowPair eighth_wide, eighth_narrow;
  GmfssGridConv eighth_from_wide, eighth_from_narrow, eighth_last;
  // At a sixteenth: cells by 2 → 128, the eighth's features folded → 128, then both → 190.
  NeuflowPair sixteenth_image, sixteenth_fold;
  GmfssGridConv sixteenth_from_image, sixteenth_from_fold, sixteenth_last;
  std::array<NeuflowAttention, 2> attention;
  std::vector<float> scale, shift;  // of the tokens after the attention
  NeuflowPair features, context;    // the merges of both scales, a GELU between the two
  NeuflowRefine coarse, fine;
  GmflowConv image_cells;  // 1 × 1, the cells by 8 → 128, whose LeakyReLU is the next one's
  GmfssGridConv image_last;
  // [flow, the image's features] → 256, cut by input, then 512, a ReLU after each.
  GmfssGridConv mask_flow, mask_features, mask_next;
  GmflowConv mask_last;  // 1 × 1 → nine logits for each of the 64 pixels, [tap][pixel]
};

}  // namespace kirari::onnx
