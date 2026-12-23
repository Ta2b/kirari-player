// CPU reference, in double, of what links the convolutions of fused DistilDRBA (spec/drba_fused.h): each
// operator of the ONNX graph (reduction of the images and of their encodings, DepthToSpace, Resize, warp,
// Concat, sigmoid mask, blend) is applied one after the other. No fp16 rounding. Tests:
// tests/unit/kernels/drba_fused_test.cpp; the CUDA kernels are compared against it
// (tests/unit/backend_cuda/drba_fused_test.cpp).
#pragma once

#include <vector>

#include "kernels/spec/drba_fused.h"

namespace kirari::kernels::ref {

// What the glue reads: the three RGB images in the order of time (9 h × w planes), their encodings (48 planes
// at 1 / tail of the image), the instant from the first image, 0, to the last one, 1 (DrbaCall::u), and the
// outputs Y_k of the blocks already computed (52 channels at half the block's input resolution).
struct DrbaFusedState {
  DrbaFusedPlan plan;
  int height = 0;
  int width = 0;
  std::vector<double> images;
  std::vector<double> encode;
  double instant = 0.0;
  std::vector<std::vector<double>> y;
};

// The nine planes of the images reduced by reduce, one of drba_fused_reduce: what a block reads of them, and
// the encoder at the smallest.
std::vector<double> drba_fused_images(const DrbaFusedState& state, int reduce);

// Input X_k of block k: y[0..k-1] must be there (k = 0: none).
std::vector<double> drba_fused_block_input(const DrbaFusedState& state, int k);

// The end of the network, once the outputs of the three blocks are known, at the size of the images.
struct DrbaFusedMotion {
  std::vector<double> flow;  // 4 planes: towards the middle image, then towards the chosen side
  std::vector<double> mask;  // 1 plane: mask after sigmoid
};
DrbaFusedMotion drba_fused_motion(const DrbaFusedState& state);

// The image that a motion gives at the instant, 3 planes: the middle one and the chosen side warped by the
// flow, blended by the mask.
std::vector<double> drba_fused_image(const DrbaFusedState& state, const DrbaFusedMotion& motion);

}  // namespace kirari::kernels::ref
